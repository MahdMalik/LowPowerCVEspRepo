#pragma once

#include "driver/i2c_master.h"
#include "esp_err.h"

// Shared I2C bus: camera SCCB + INA226 both live on it.
// Must match menuconfig: Camera configuration -> "I2C peripheral to use for SCCB" (I2C1)
#define SHARED_I2C_PORT I2C_NUM_1
#define SHARED_I2C_SDA  8
#define SHARED_I2C_SCL  9

// Owns the I2C master bus. Created once in app_main and handed to the
// PowerMonitor (adds the INA226 as a device) and the Camera (the esp32-camera
// driver attaches to the existing bus on SHARED_I2C_PORT).
class I2CBus {
public:
    esp_err_t init();

    bool ready() const { return handle_ != nullptr; }
    i2c_master_bus_handle_t handle() const { return handle_; }
    i2c_port_num_t port() const { return SHARED_I2C_PORT; }

private:
    i2c_master_bus_handle_t handle_ = nullptr;
};
