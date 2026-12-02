#pragma once

#include <stdint.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_err.h"
#include "sdkconfig.h"

#ifdef CONFIG_BLINK_LED_STRIP
#include "led_strip.h"
#endif

// GPIO / period come from menuconfig -> Example Configuration.
#define BLINK_GPIO      CONFIG_BLINK_GPIO
#define BLINK_PERIOD_MS CONFIG_BLINK_PERIOD

// The original Blink Example LED (plain GPIO or addressable strip, chosen in
// menuconfig), toggled by its own task as a heartbeat.
class StatusLed {
public:
    void init();
    void set(bool on);

    esp_err_t startBlinkTask(int core, int priority, uint32_t stack_bytes);

private:
    static void taskEntry(void *arg);
    void taskLoop();

    bool on_ = false;
    TaskHandle_t task_ = nullptr;
#ifdef CONFIG_BLINK_LED_STRIP
    led_strip_handle_t strip_ = nullptr;
#endif
};
