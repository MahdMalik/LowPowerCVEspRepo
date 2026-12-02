#include "i2c_bus.h"

#include "esp_log.h"
#include "logger.h"

static const char *TAG = "i2c_bus";

esp_err_t I2CBus::init()
{
    i2c_master_bus_config_t bus_cfg = {};
    bus_cfg.i2c_port = SHARED_I2C_PORT;
    bus_cfg.sda_io_num = (gpio_num_t)SHARED_I2C_SDA;
    bus_cfg.scl_io_num = (gpio_num_t)SHARED_I2C_SCL;
    bus_cfg.clk_source = I2C_CLK_SRC_DEFAULT;
    bus_cfg.glitch_ignore_cnt = 7;
    // Weak internal pull-ups as a fallback; external pull-ups
    // (often already on the INA226/camera modules) are better.
    bus_cfg.flags.enable_internal_pullup = true;

    esp_err_t err = i2c_new_master_bus(&bus_cfg, &handle_);
    if (err != ESP_OK) {
        LOGE(LOG_HIGH, "I2C bus init failed: %s", esp_err_to_name(err));
        handle_ = nullptr;
    }
    return err;
}
