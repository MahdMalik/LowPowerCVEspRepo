/*
Blink + OV7670 Camera Test + INA226 power monitor

Keeps the original ESP-IDF Blink Example and adds:
- Shared I2C bus (GPIO8 SDA / GPIO9 SCL) created here and handed to the camera
- INA226 communication check (address probe + manufacturer/die ID)
- INA226 bus voltage / current / power logging once per second
- OV7670 camera initialization (SCCB over the shared bus)
- Continuous QVGA RGB565 frame capture
- Frame buffers allocated in external PSRAM
- FPS reporting
*/

#include <stdio.h>
#include <inttypes.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "driver/gpio.h"
#include "driver/i2c_master.h"
#include "esp_log.h"
#include "esp_err.h"
#include "led_strip.h"
#include "sdkconfig.h"
#include "esp_camera.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"

static const char *TAG = "example";

// --------------------------------------------------
// LED configuration (original Blink Example)
// --------------------------------------------------

#define BLINK_GPIO CONFIG_BLINK_GPIO

static uint8_t s_led_state = 0;

#ifdef CONFIG_BLINK_LED_STRIP

static led_strip_handle_t led_strip;

static void blink_led(void)
{
    if (s_led_state) {
        led_strip_set_pixel(led_strip, 0, 16, 16, 16);
        led_strip_refresh(led_strip);
    } else {
        led_strip_clear(led_strip);
    }
}

static void configure_led(void)
{
    ESP_LOGI(TAG, "Example configured to blink addressable LED!");

    led_strip_config_t strip_config = {
        .strip_gpio_num = BLINK_GPIO,
        .max_leds = 1,
    };

#if CONFIG_BLINK_LED_STRIP_BACKEND_RMT
    led_strip_rmt_config_t rmt_config = {
        .resolution_hz = 10 * 1000 * 1000,
        .flags.with_dma = false,
    };

    ESP_ERROR_CHECK(
        led_strip_new_rmt_device(
            &strip_config, &rmt_config, &led_strip
        )
    );

#elif CONFIG_BLINK_LED_STRIP_BACKEND_SPI
    led_strip_spi_config_t spi_config = {
        .spi_bus = SPI2_HOST,
        .flags.with_dma = true,
    };

    ESP_ERROR_CHECK(
        led_strip_new_spi_device(
            &strip_config, &spi_config, &led_strip
        )
    );
#else
#error "unsupported LED strip backend"
#endif

    led_strip_clear(led_strip);
}

#elif CONFIG_BLINK_LED_GPIO

static void blink_led(void)
{
    gpio_set_level(BLINK_GPIO, s_led_state);
}

static void configure_led(void)
{
    ESP_LOGI(TAG, "Example configured to blink GPIO LED!");

    gpio_reset_pin(BLINK_GPIO);
    gpio_set_direction(BLINK_GPIO, GPIO_MODE_OUTPUT);
}

#else
#error "unsupported LED type"
#endif

// --------------------------------------------------
// OV7670 pin configuration
// --------------------------------------------------

#define CAM_PIN_VSYNC 16
#define CAM_PIN_HREF  17
#define CAM_PIN_PCLK  15
#define CAM_PIN_XCLK  18

#define CAM_PIN_D0 1
#define CAM_PIN_D1 2
#define CAM_PIN_D2 42
#define CAM_PIN_D3 47
#define CAM_PIN_D4 21
#define CAM_PIN_D5 39
#define CAM_PIN_D6 40
#define CAM_PIN_D7 41

#define CAM_PIN_SDA 8
#define CAM_PIN_SCL 9

// RESET and PWDN are not connected
#define CAM_PIN_RESET -1
#define CAM_PIN_PWDN  -1

// --------------------------------------------------
// Shared I2C bus (camera SCCB + INA226)
// --------------------------------------------------

// Must match menuconfig: Camera configuration -> "I2C peripheral to use for SCCB" (I2C1)
#define SHARED_I2C_PORT   I2C_NUM_1
#define SHARED_I2C_SDA    CAM_PIN_SDA
#define SHARED_I2C_SCL    CAM_PIN_SCL
#define INA226_I2C_HZ     100000

static i2c_master_bus_handle_t s_i2c_bus = NULL;

static esp_err_t shared_i2c_init(void)
{
    i2c_master_bus_config_t bus_cfg = {
        .i2c_port = SHARED_I2C_PORT,
        .sda_io_num = SHARED_I2C_SDA,
        .scl_io_num = SHARED_I2C_SCL,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        // Weak internal pull-ups as a fallback; external pull-ups
        // (often already on the INA226/camera modules) are better.
        .flags.enable_internal_pullup = true,
    };

    esp_err_t err = i2c_new_master_bus(&bus_cfg, &s_i2c_bus);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "I2C bus init failed: %s", esp_err_to_name(err));
    }
    return err;
}

// --------------------------------------------------
// INA226 power monitor
// --------------------------------------------------

#define INA226_ADDR_FIRST      0x40   // A0 = A1 = GND
#define INA226_ADDR_LAST       0x4F   // all other address-pin combinations

#define INA226_REG_CONFIG      0x00
#define INA226_REG_SHUNT_V     0x01   // 2.5 uV / LSB, signed
#define INA226_REG_BUS_V       0x02   // 1.25 mV / LSB, unsigned
#define INA226_REG_POWER       0x03   // 25 * current LSB
#define INA226_REG_CURRENT     0x04   // current LSB, signed
#define INA226_REG_CALIB       0x05
#define INA226_REG_MFR_ID      0xFE   // expect 0x5449 ("TI")
#define INA226_REG_DIE_ID      0xFF   // expect 0x2260

// 0x4527 = 16 samples averaged, 1.1 ms conversions (bus + shunt), continuous mode
#define INA226_CONFIG_VALUE    0x4527

// Most INA226 breakout boards use a 0.1 ohm shunt (marked "R100").
// CHECK YOUR MODULE: if the resistor is different, change this.
#define INA226_SHUNT_OHMS      0.1
// 50 uA/LSB -> max measurable current = 50 uA * 32768 = 1.64 A
#define INA226_CURRENT_LSB_A   0.00005
// CAL = 0.00512 / (Current_LSB * R_shunt)  -> 1024 for the values above
#define INA226_CAL_VALUE       ((uint16_t)(0.00512 / (INA226_CURRENT_LSB_A * INA226_SHUNT_OHMS) + 0.5))
#define INA226_POWER_LSB_W     (25.0 * INA226_CURRENT_LSB_A)

static i2c_master_dev_handle_t s_ina_dev = NULL;

typedef struct {
    float bus_v;
    float shunt_mv;
    float current_ma;
    float power_mw;
} ina226_sample_t;

static esp_err_t ina226_read_reg(uint8_t reg, uint16_t *val)
{
    uint8_t buf[2];
    esp_err_t err = i2c_master_transmit_receive(s_ina_dev, &reg, 1, buf, 2, 100);
    if (err == ESP_OK) {
        *val = ((uint16_t)buf[0] << 8) | buf[1];   // INA226 sends MSB first
    }
    return err;
}

static esp_err_t ina226_write_reg(uint8_t reg, uint16_t val)
{
    uint8_t buf[3] = { reg, (uint8_t)(val >> 8), (uint8_t)(val & 0xFF) };
    return i2c_master_transmit(s_ina_dev, buf, sizeof(buf), 100);
}

static esp_err_t ina226_init(void)
{
    // Step 1: find the device. Probe the whole INA226 address range.
    int found_addr = -1;
    for (int addr = INA226_ADDR_FIRST; addr <= INA226_ADDR_LAST; addr++) {
        if (i2c_master_probe(s_i2c_bus, addr, 50) == ESP_OK) {
            ESP_LOGI(TAG, "INA226: device answered at 0x%02X", addr);
            found_addr = addr;
            break;
        }
    }

    if (found_addr < 0) {
        ESP_LOGE(TAG, "INA226: no device in 0x40-0x4F. Check SDA/SCL, VCC, GND and pull-ups.");
        return ESP_ERR_NOT_FOUND;
    }

    i2c_device_config_t dev_cfg = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = found_addr,
        .scl_speed_hz = INA226_I2C_HZ,
    };

    esp_err_t err = i2c_master_bus_add_device(s_i2c_bus, &dev_cfg, &s_ina_dev);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "INA226: add device failed: %s", esp_err_to_name(err));
        return err;
    }

    // Step 2: confirm it really is an INA226 by reading its ID registers.
    uint16_t mfr = 0, die = 0;
    err = ina226_read_reg(INA226_REG_MFR_ID, &mfr);
    if (err == ESP_OK) {
        err = ina226_read_reg(INA226_REG_DIE_ID, &die);
    }
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "INA226: ID read failed: %s", esp_err_to_name(err));
        return err;
    }

    ESP_LOGI(TAG, "INA226: manufacturer ID = 0x%04X (expect 0x5449), die ID = 0x%04X (expect 0x2260)",
             mfr, die);

    if (mfr != 0x5449) {
        ESP_LOGE(TAG, "INA226: unexpected manufacturer ID, not talking to an INA226?");
        return ESP_ERR_INVALID_RESPONSE;
    }

    // Step 3: configure and calibrate, then read the calibration back to prove writes work.
    ESP_ERROR_CHECK_WITHOUT_ABORT(ina226_write_reg(INA226_REG_CONFIG, INA226_CONFIG_VALUE));
    ESP_ERROR_CHECK_WITHOUT_ABORT(ina226_write_reg(INA226_REG_CALIB, INA226_CAL_VALUE));

    uint16_t cal_readback = 0;
    err = ina226_read_reg(INA226_REG_CALIB, &cal_readback);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "INA226: calibration readback failed: %s", esp_err_to_name(err));
        return err;
    }

    ESP_LOGI(TAG, "INA226: calibration wrote 0x%04X, read back 0x%04X %s",
             INA226_CAL_VALUE, cal_readback,
             cal_readback == INA226_CAL_VALUE ? "(OK)" : "(MISMATCH)");

    return (cal_readback == INA226_CAL_VALUE) ? ESP_OK : ESP_ERR_INVALID_RESPONSE;
}

static esp_err_t ina226_read(ina226_sample_t *out)
{
    uint16_t shunt_raw, bus_raw, power_raw, current_raw;

    esp_err_t err = ina226_read_reg(INA226_REG_SHUNT_V, &shunt_raw);
    if (err != ESP_OK) return err;
    err = ina226_read_reg(INA226_REG_BUS_V, &bus_raw);
    if (err != ESP_OK) return err;
    err = ina226_read_reg(INA226_REG_CURRENT, &current_raw);
    if (err != ESP_OK) return err;
    err = ina226_read_reg(INA226_REG_POWER, &power_raw);
    if (err != ESP_OK) return err;

    out->shunt_mv   = (int16_t)shunt_raw * 0.0025f;                          // 2.5 uV/LSB
    out->bus_v      = bus_raw * 0.00125f;                                    // 1.25 mV/LSB
    out->current_ma = (int16_t)current_raw * (float)INA226_CURRENT_LSB_A * 1000.0f;
    out->power_mw   = power_raw * (float)INA226_POWER_LSB_W * 1000.0f;

    return ESP_OK;
}

static void power_task(void *pvParameters)
{
    while (1) {
        ina226_sample_t s;

        if (ina226_read(&s) == ESP_OK) {
            ESP_LOGI(TAG,
                     "INA226 | Bus: %.3f V | Shunt: %.3f mV | Current: %.2f mA | Power: %.1f mW",
                     s.bus_v, s.shunt_mv, s.current_ma, s.power_mw);
        } else {
            ESP_LOGE(TAG, "INA226 read failed");
        }

        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}

// --------------------------------------------------
// Camera initialization
// --------------------------------------------------

static esp_err_t configure_camera(void)
{
    camera_config_t config = {
        .pin_pwdn = CAM_PIN_PWDN,
        .pin_reset = CAM_PIN_RESET,

        .pin_xclk = CAM_PIN_XCLK,

        // SDA = -1 tells the driver to use the I2C bus that was already
        // created on this port (shared with the INA226) instead of making its own.
        .pin_sccb_sda = -1,
        .pin_sccb_scl = -1,
        .sccb_i2c_port = SHARED_I2C_PORT,

        .pin_d0 = CAM_PIN_D0,
        .pin_d1 = CAM_PIN_D1,
        .pin_d2 = CAM_PIN_D2,
        .pin_d3 = CAM_PIN_D3,
        .pin_d4 = CAM_PIN_D4,
        .pin_d5 = CAM_PIN_D5,
        .pin_d6 = CAM_PIN_D6,
        .pin_d7 = CAM_PIN_D7,

        .pin_vsync = CAM_PIN_VSYNC,
        .pin_href = CAM_PIN_HREF,
        .pin_pclk = CAM_PIN_PCLK,

        .xclk_freq_hz = 20000000,

        .ledc_timer = LEDC_TIMER_0,
        .ledc_channel = LEDC_CHANNEL_0,

        .pixel_format = PIXFORMAT_RGB565,
        .frame_size = FRAMESIZE_QVGA,

        // Store captured images in external PSRAM
        .fb_location = CAMERA_FB_IN_PSRAM,

        .fb_count = 2,
        .grab_mode = CAMERA_GRAB_LATEST,
    };

    ESP_LOGI(TAG, "Initializing OV7670...");

    esp_err_t err = esp_camera_init(&config);

    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Camera initialization failed: %s",
                 esp_err_to_name(err));
        return err;
    }

    ESP_LOGI(TAG, "Camera initialized successfully!");

    return ESP_OK;
}

// --------------------------------------------------
// Camera capture task
// --------------------------------------------------

static void camera_task(void *pvParameters)
{
    uint32_t frame_count = 0;
    uint32_t failed_count = 0;
    int64_t start_time = esp_timer_get_time();

    while (1) {
        camera_fb_t *fb = esp_camera_fb_get();

        if (fb == NULL) {
            failed_count++;
            continue;
        }

        frame_count++;
        esp_camera_fb_return(fb);

        if (frame_count % 30 == 0) {
            int64_t elapsed = esp_timer_get_time() - start_time;

            float fps = frame_count * 1000000.0f / elapsed;

            ESP_LOGI(TAG,
                     "FPS: %.2f | Frames: %" PRIu32 " | Failed: %" PRIu32,
                     fps, frame_count, failed_count);
        }
    }
}

// --------------------------------------------------
// Main application
// --------------------------------------------------

void app_main(void)
{
    // Initialize original LED
    configure_led();

    // Check PSRAM
    size_t psram_total =
        heap_caps_get_total_size(MALLOC_CAP_SPIRAM);

    size_t psram_free =
        heap_caps_get_free_size(MALLOC_CAP_SPIRAM);

    ESP_LOGI(TAG, "PSRAM total: %u bytes",
             (unsigned)psram_total);

    ESP_LOGI(TAG, "PSRAM free: %u bytes",
             (unsigned)psram_free);

    if (psram_total == 0) {
        ESP_LOGE(TAG, "PSRAM unavailable!");
        return;
    }

    // Create the shared I2C bus first; both the INA226 and the camera use it
    bool i2c_ok = (shared_i2c_init() == ESP_OK);

    // INA226: check communication, then start power logging
    if (i2c_ok) {
        if (ina226_init() == ESP_OK) {
            BaseType_t ok = xTaskCreate(power_task, "power_task", 3072, NULL, 4, NULL);
            if (ok != pdPASS) {
                ESP_LOGE(TAG, "Failed to create power task!");
            }
        } else {
            ESP_LOGE(TAG, "INA226 setup failed. Continuing without power monitoring.");
        }
    }

    // Initialize camera (needs the I2C bus, so skip if the bus failed)
    esp_err_t err = i2c_ok ? configure_camera() : ESP_FAIL;

    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Camera setup failed. LED will continue blinking.");
    } else {
        // Run camera capture independently of LED blinking
        BaseType_t task_created = xTaskCreate(
            camera_task,
            "camera_task",
            4096,
            NULL,
            5,
            NULL
        );

        if (task_created != pdPASS) {
            ESP_LOGE(TAG, "Failed to create camera task!");
        }
    }

    // Original Blink Example loop
    while (1) {
        ESP_LOGI(TAG, "Turning the LED %s!",
                 s_led_state ? "ON" : "OFF");

        blink_led();

        s_led_state = !s_led_state;

        vTaskDelay(CONFIG_BLINK_PERIOD / portTICK_PERIOD_MS);
    }
}