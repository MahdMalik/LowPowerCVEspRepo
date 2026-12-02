#include "status_led.h"

#include "driver/gpio.h"
#include "esp_log.h"
#include "logger.h"

static const char *TAG = "led";

#ifdef CONFIG_BLINK_LED_STRIP

void StatusLed::init()
{
    LOGI(LOG_NORMAL, "Example configured to blink addressable LED!");

    led_strip_config_t strip_config = {};
    strip_config.strip_gpio_num = BLINK_GPIO;
    strip_config.max_leds = 1;

#if CONFIG_BLINK_LED_STRIP_BACKEND_RMT
    led_strip_rmt_config_t rmt_config = {};
    rmt_config.resolution_hz = 10 * 1000 * 1000;
    rmt_config.flags.with_dma = false;
    ESP_ERROR_CHECK(led_strip_new_rmt_device(&strip_config, &rmt_config, &strip_));
#elif CONFIG_BLINK_LED_STRIP_BACKEND_SPI
    led_strip_spi_config_t spi_config = {};
    spi_config.spi_bus = SPI2_HOST;
    spi_config.flags.with_dma = true;
    ESP_ERROR_CHECK(led_strip_new_spi_device(&strip_config, &spi_config, &strip_));
#else
#error "unsupported LED strip backend"
#endif

    led_strip_clear(strip_);
}

void StatusLed::set(bool on)
{
    on_ = on;
    if (on) {
        led_strip_set_pixel(strip_, 0, 16, 16, 16);
        led_strip_refresh(strip_);
    } else {
        led_strip_clear(strip_);
    }
}

#elif CONFIG_BLINK_LED_GPIO

void StatusLed::init()
{
    LOGI(LOG_NORMAL, "Example configured to blink GPIO LED!");
    gpio_reset_pin((gpio_num_t)BLINK_GPIO);
    gpio_set_direction((gpio_num_t)BLINK_GPIO, GPIO_MODE_OUTPUT);
}

void StatusLed::set(bool on)
{
    on_ = on;
    gpio_set_level((gpio_num_t)BLINK_GPIO, on ? 1 : 0);
}

#else
#error "unsupported LED type"
#endif

esp_err_t StatusLed::startBlinkTask(int core, int priority, uint32_t stack_bytes)
{
    if (task_ != nullptr) {
        return ESP_OK;
    }
    BaseType_t ok = xTaskCreatePinnedToCore(taskEntry, "blink_task", stack_bytes,
                                            this, priority, &task_, core);
    if (ok != pdPASS) {
        task_ = nullptr;
        LOGE(LOG_HIGH, "Failed to create blink task!");
        return ESP_ERR_NO_MEM;
    }
    return ESP_OK;
}

void StatusLed::taskEntry(void *arg)
{
    static_cast<StatusLed *>(arg)->taskLoop();
}

void StatusLed::taskLoop()
{
    while (true) {
        set(!on_);
        vTaskDelay(pdMS_TO_TICKS(BLINK_PERIOD_MS));
    }
}
