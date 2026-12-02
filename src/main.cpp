/*
Blink + OV7670 Camera + INA226 power monitor + TFLite Micro hand-landmark inference

Objects (all created here, live for the whole program):
- I2CBus       shared I2C bus (GPIO8 SDA / GPIO9 SCL) for camera SCCB + INA226
- PowerMonitor INA226, sampled every 10 ms by its own task, integrates energy
- Camera       OV7670, QVGA RGB565 frames in PSRAM, crop/convert to model input
- Model        TFLite Micro; capture -> preprocess -> Invoke, keeps last result
- StatusLed    original Blink Example LED, toggled by its own task
- WifiConnection SoftAP + WebSocket server (ws://192.168.4.1/ws) for the website
- MessageHandler answers website requests (camera frame, model inference)

Tasks:
- inference   (core 1) owned by Model; runs only Invoke(), woken per frame
- frame_task  (core 0) waits for a website request, then capture (+ inference
                       on core 1), reply, log. Without Wi-Fi: runs in a loop.
- power_task  (core 0) INA226 sampling
- blink_task  (core 0) LED heartbeat
- wifi + httpd (core 0) Wi-Fi driver, lwIP and the WebSocket server
- main task   (core 0) setup, then logs power once per second
*/

#include <stdio.h>
#include <inttypes.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "esp_log.h"
#include "logger.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_task_wdt.h"

#include "env.h"
#include "i2c_bus.h"
#include "power_monitor.h"
#include "camera.h"
#include "model.h"
#include "status_led.h"
#include "wifi_connection.h"
#include "message_handler.h"

static const char *TAG = "app";

static I2CBus s_i2c;
static PowerMonitor s_power;
static Camera s_camera;
static Model s_model(s_camera, &s_power);
static StatusLed s_led;
static WifiConnection s_wifi;
static MessageHandler s_handler(s_wifi, s_camera, s_model);

// --------------------------------------------------
// Frame loop (core 0)
// --------------------------------------------------

static void log_power_suffix(char *buf, size_t len)
{
    if (!s_power.running()) {
        buf[0] = '\0';
        return;
    }
    PowerSample p = s_power.getData();
    snprintf(buf, len, " | Now: %.1f mW %.2f mA | Total: %.1f mJ",
             p.power_mw, p.current_ma, p.energy_mj);
}

static void frame_task(void *pvParameters)
{
#if ENABLE_INFERENCE
    // Starts the inference worker on core 1 and blocks until the model is
    // loaded. Also prints the peak activation memory report.
    if (!s_model.init(MODEL_TASK_CORE, INFERENCE_TASK_PRIO, INFERENCE_TASK_STACK)) {
        LOGE(LOG_HIGH, "Model setup failed. Inference disabled.");
    }
#else
    LOGW(LOG_NORMAL, "ENABLE_INFERENCE is 0: no model will run");
#endif

    // Normal mode: do nothing until the website asks.
    if (s_handler.ready()) {
        LOGI(LOG_NORMAL, "Waiting for requests from the website");
        while (true) {
            s_handler.waitAndHandle();
        }
    }

    // No website link (ENABLE_WIFI off or setup failed): run continuously,
    // as before, so the board can still be benchmarked on its own.
    LOGW(LOG_NORMAL, "No website link: running %s continuously",
             s_model.ready() ? "inference" : "the camera");
    char power_str[96];
    uint32_t frames = 0;

    while (true) {
        if (s_model.ready()) {
            // Blocks this task until core 1 finishes.
            ModelResult r = s_model.runInference();
            // Camera failures are already logged (rate-limited) by the Camera.
            if (r.captured) {
                s_model.logResult(r);
            }
        } else {
            if (!s_camera.getFrame()) {
                // Never spin here: without a delay a dead camera makes this loop
                // hog the CPU and can trip the task watchdog.
                vTaskDelay(pdMS_TO_TICKS(10));
                continue;
            }
            s_camera.releaseFrame();
            frames++;

            if (frames % 30 == 0) {
                log_power_suffix(power_str, sizeof(power_str));
                LOGI(LOG_LOW, "Camera-only: %" PRIu32 " frames OK, last grab %.1f ms, "
                              "grab failures %" PRIu32 "%s",
                         frames, s_camera.lastGrabUs() / 1000.0, s_camera.failures(), power_str);
            }
        }
        // Let lower-priority tasks run between frames.
        vTaskDelay(1);
    }
}

// --------------------------------------------------
// Main application
// --------------------------------------------------

extern "C" void app_main(void)
{
    s_led.init();

    // Check PSRAM
    size_t psram_total = heap_caps_get_total_size(MALLOC_CAP_SPIRAM);
    size_t psram_free = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    LOGI(LOG_NORMAL, "PSRAM total: %u bytes", (unsigned)psram_total);
    LOGI(LOG_NORMAL, "PSRAM free: %u bytes", (unsigned)psram_free);

    if (psram_total == 0) {
        LOGE(LOG_HIGH, "PSRAM unavailable!");
        s_led.startBlinkTask(HOUSEKEEPING_CORE, BLINK_TASK_PRIO, BLINK_TASK_STACK);
        return;
    }

    // Wi-Fi and the send buffer first: they need their memory before the
    // tensor arena claims most of the PSRAM. A failure here does not stop
    // the rest; the frame task then runs continuously instead.
    if (ENABLE_WIFI) {
        if (s_wifi.init(HOUSEKEEPING_CORE) != ESP_OK) {
            LOGE(LOG_HIGH, "Wi-Fi setup failed. Continuing without the website link.");
        } else if (s_handler.init() != ESP_OK) {
            LOGE(LOG_HIGH, "Message handler setup failed. Continuing without the website link.");
        } else if (Logger::init(s_wifi, HOUSEKEEPING_CORE) != ESP_OK) {
            LOGE(LOG_HIGH, "Logger setup failed. Logs stay on serial.");
        }
    }

    // Create the shared I2C bus first; both the INA226 and the camera use it
    bool i2c_ok = (s_i2c.init() == ESP_OK);

    // INA226: check communication, then start background sampling
    if (ENABLE_POWER_MONITOR && i2c_ok) {
        if (s_power.init(s_i2c) == ESP_OK) {
            s_power.start(HOUSEKEEPING_CORE, POWER_TASK_PRIO, POWER_TASK_STACK);
        } else {
            LOGE(LOG_HIGH, "INA226 setup failed. Continuing without power monitoring.");
        }
    }

    // Initialize camera (needs the I2C bus, so skip if the bus failed)
    esp_err_t err = i2c_ok ? s_camera.init(s_i2c) : ESP_FAIL;

    if (err != ESP_OK) {
        LOGE(LOG_HIGH, "Camera setup failed. LED will continue blinking.");
    } else {
        // One FP32 inference takes seconds and never yields, so the idle task
        // on its core cannot run and the task watchdog would reset the chip.
        // Run inference on its own core and stop watching only that core's idle task.
        esp_task_wdt_config_t wdt_cfg = {};
        wdt_cfg.timeout_ms = 5000;
        wdt_cfg.idle_core_mask = (1 << HOUSEKEEPING_CORE);
        wdt_cfg.trigger_panic = true;
        esp_err_t wdt_err = esp_task_wdt_reconfigure(&wdt_cfg);
        if (wdt_err != ESP_OK) {
            LOGW(LOG_NORMAL, "Could not relax task watchdog: %s", esp_err_to_name(wdt_err));
        }

        BaseType_t task_created = xTaskCreatePinnedToCore(
            frame_task, "frame_task", FRAME_TASK_STACK, NULL,
            FRAME_TASK_PRIO, NULL, HOUSEKEEPING_CORE);

        if (task_created != pdPASS) {
            LOGE(LOG_HIGH, "Failed to create frame task!");
        }
    }

    s_led.startBlinkTask(HOUSEKEEPING_CORE, BLINK_TASK_PRIO, BLINK_TASK_STACK);

    // Idle-time power log, once per second (the per-frame log has the
    // inference numbers).
    while (true) {
        vTaskDelay(pdMS_TO_TICKS(1000));

        if (!s_power.running()) {
            continue;
        }
        PowerSample p = s_power.getData();
        if (p.valid) {
            LOGI(LOG_LOW,
                     "INA226 | Bus: %.3f V | Shunt: %.3f mV | Current: %.2f mA | Power: %.1f mW | "
                     "Energy: %.1f mJ | Samples: %" PRIu32 " | Read errors: %" PRIu32,
                     p.bus_v, p.shunt_mv, p.current_ma, p.power_mw,
                     p.energy_mj, p.sample_count, p.error_count);
        }
    }
}
