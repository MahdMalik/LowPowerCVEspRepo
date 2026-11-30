
    /*
    Blink + OV7670 Camera Test

    Keeps the original ESP-IDF Blink Example and adds:
    - OV7670 camera initialization
    - SCCB communication over SDA/SCL
    - Continuous QQVGA RGB565 frame capture
    - Frame buffers allocated in external PSRAM
    */

    #include <stdio.h>
    #include <inttypes.h>

    #include "freertos/FreeRTOS.h"
    #include "freertos/task.h"

    #include "driver/gpio.h"
    #include "esp_log.h"
    #include "esp_err.h"
    #include "led_strip.h"
    #include "sdkconfig.h"
    #include "esp_camera.h"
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
    #define CAM_PIN_D4 21   // was 38
    #define CAM_PIN_D5 39
    #define CAM_PIN_D6 40
    #define CAM_PIN_D7 41

    #define CAM_PIN_SDA 8
    #define CAM_PIN_SCL 9

    // RESET and PWDN are not connected
    #define CAM_PIN_RESET -1
    #define CAM_PIN_PWDN  -1

    // --------------------------------------------------
    // Camera initialization
    // --------------------------------------------------

    static esp_err_t configure_camera(void)
    {
        camera_config_t config = {
            .pin_pwdn = CAM_PIN_PWDN,
            .pin_reset = CAM_PIN_RESET,

            .pin_xclk = CAM_PIN_XCLK,

            .pin_sccb_sda = CAM_PIN_SDA,
            .pin_sccb_scl = CAM_PIN_SCL,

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

            .xclk_freq_hz = 10000000,

            .ledc_timer = LEDC_TIMER_0,
            .ledc_channel = LEDC_CHANNEL_0,

            .pixel_format = PIXFORMAT_RGB565,
            .frame_size = FRAMESIZE_QQVGA,

            // Store captured images in external PSRAM
            .fb_location = CAMERA_FB_IN_PSRAM,

            .fb_count = 1,
            .grab_mode = CAMERA_GRAB_WHEN_EMPTY,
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

        while (1) {
            camera_fb_t *fb = esp_camera_fb_get();

            if (fb == NULL) {
                ESP_LOGE(TAG, "Failed to capture frame!");
                vTaskDelay(pdMS_TO_TICKS(500));
                continue;
            }

            frame_count++;

            ESP_LOGI(TAG,
                    "Frame %" PRIu32
                    " | %zux%zu | %zu bytes",
                    frame_count,
                    fb->width,
                    fb->height,
                    fb->len);

            // Image data is available at fb->buf.
            // Process your TinyML input here later.

            esp_camera_fb_return(fb);

            vTaskDelay(pdMS_TO_TICKS(100));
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

        // Initialize camera
        esp_err_t err = configure_camera();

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
