/*
Blink + OV7670 Camera + INA226 power monitor + TFLite Micro hand-landmark inference

Objects (all created here, live for the whole program):
- I2CBus       shared I2C bus (GPIO8 SDA / GPIO9 SCL) for camera SCCB + INA226
- PowerMonitor INA226, sampled every 10 ms by its own task, integrates energy
- Camera       OV7670, QVGA RGB565 frames in PSRAM, crop/convert to model input
- Model        TFLite Micro; capture -> preprocess -> Invoke, keeps last result
- StatusLed    original Blink Example LED, toggled by its own task

Tasks:
- inference   (core 1) owned by Model; runs only Invoke(), woken per frame
- frame_task  (core 0) capture + preprocess, waits on inference, logs each frame
- power_task  (core 0) INA226 sampling
- blink_task  (core 0) LED heartbeat
- main task   (core 0) setup, then logs power once per second
*/

#include <stdio.h>
#include <inttypes.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "esp_log.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_task_wdt.h"

#include "env.h"
#include "i2c_bus.h"
#include "power_monitor.h"
#include "camera.h"
#include "model.h"
#include "status_led.h"

static const char *TAG = "app";

static I2CBus s_i2c;
static PowerMonitor s_power;
static Camera s_camera;
static Model s_model(s_camera, &s_power);
static StatusLed s_led;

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
    char power_str[96];

#if ENABLE_INFERENCE
    // Starts the inference worker on core 1 and blocks until the model is loaded.
    if (!s_model.init(MODEL_TASK_CORE, INFERENCE_TASK_PRIO, INFERENCE_TASK_STACK)) {
        ESP_LOGE(TAG, "Model setup failed. Inference disabled.");
        vTaskDelete(NULL);
        return;
    }

    while (true) {
        // Blocks this task until core 1 finishes; core 0 keeps running the
        // other tasks meanwhile.
        ModelResult r = s_model.runInference();

        // Camera failures are already logged (rate-limited) by the Camera.
        if (r.captured) {
            log_power_suffix(power_str, sizeof(power_str));

            if (r.energy_valid) {
                ESP_LOGI(TAG,
                         "Frame %" PRIu32 " | Cam: %.1f ms | Pre: %.1f ms | Model: %.1f ms | "
                         "Inference energy: %.1f mJ (avg %.1f mW) | "
                         "Cam fails: %" PRIu32 " | Model fails: %" PRIu32 " | Out[0..1]: %.2f %.2f%s",
                         r.frame, r.cam_us / 1000.0, r.preprocess_us / 1000.0, r.invoke_us / 1000.0,
                         r.invoke_energy_mj, r.invoke_avg_power_mw,
                         r.cam_failures, r.model_failures,
                         r.count > 0 ? r.values[0] : 0.0f, r.count > 1 ? r.values[1] : 0.0f,
                         power_str);
            } else {
                ESP_LOGI(TAG,
                         "Frame %" PRIu32 " | Cam: %.1f ms | Pre: %.1f ms | Model: %.1f ms | "
                         "Cam fails: %" PRIu32 " | Model fails: %" PRIu32 " | Out[0..1]: %.2f %.2f%s",
                         r.frame, r.cam_us / 1000.0, r.preprocess_us / 1000.0, r.invoke_us / 1000.0,
                         r.cam_failures, r.model_failures,
                         r.count > 0 ? r.values[0] : 0.0f, r.count > 1 ? r.values[1] : 0.0f,
                         power_str);
            }
        }

        // Let lower-priority tasks run between frames.
        vTaskDelay(1);
    }
#else
    ESP_LOGW(TAG, "ENABLE_INFERENCE is 0: camera-only mode, no model will run");
    uint32_t frames = 0;

    while (true) {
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
            ESP_LOGI(TAG, "Camera-only: %" PRIu32 " frames OK, last grab %.1f ms, "
                          "grab failures %" PRIu32 "%s",
                     frames, s_camera.lastGrabUs() / 1000.0, s_camera.failures(), power_str);
        }
        vTaskDelay(1);
    }
#endif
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
    ESP_LOGI(TAG, "PSRAM total: %u bytes", (unsigned)psram_total);
    ESP_LOGI(TAG, "PSRAM free: %u bytes", (unsigned)psram_free);

    if (psram_total == 0) {
        ESP_LOGE(TAG, "PSRAM unavailable!");
        s_led.startBlinkTask(HOUSEKEEPING_CORE, BLINK_TASK_PRIO, BLINK_TASK_STACK);
        return;
    }

    // Create the shared I2C bus first; both the INA226 and the camera use it
    bool i2c_ok = (s_i2c.init() == ESP_OK);

    // INA226: check communication, then start background sampling
    if (ENABLE_POWER_MONITOR && i2c_ok) {
        if (s_power.init(s_i2c) == ESP_OK) {
            s_power.start(HOUSEKEEPING_CORE, POWER_TASK_PRIO, POWER_TASK_STACK);
        } else {
            ESP_LOGE(TAG, "INA226 setup failed. Continuing without power monitoring.");
        }
    }

    // Initialize camera (needs the I2C bus, so skip if the bus failed)
    esp_err_t err = i2c_ok ? s_camera.init(s_i2c) : ESP_FAIL;

    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Camera setup failed. LED will continue blinking.");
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
            ESP_LOGW(TAG, "Could not relax task watchdog: %s", esp_err_to_name(wdt_err));
        }

        BaseType_t task_created = xTaskCreatePinnedToCore(
            frame_task, "frame_task", FRAME_TASK_STACK, NULL,
            FRAME_TASK_PRIO, NULL, HOUSEKEEPING_CORE);

        if (task_created != pdPASS) {
            ESP_LOGE(TAG, "Failed to create frame task!");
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
            ESP_LOGI(TAG,
                     "INA226 | Bus: %.3f V | Shunt: %.3f mV | Current: %.2f mA | Power: %.1f mW | "
                     "Energy: %.1f mJ | Samples: %" PRIu32 " | Read errors: %" PRIu32,
                     p.bus_v, p.shunt_mv, p.current_ma, p.power_mw,
                     p.energy_mj, p.sample_count, p.error_count);
        }
    }
}
