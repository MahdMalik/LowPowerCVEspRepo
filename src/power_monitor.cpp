#include "power_monitor.h"

#include <inttypes.h>

#include "esp_log.h"
#include "logger.h"
#include "esp_timer.h"

#include "i2c_bus.h"

static const char *TAG = "power";

// FreeRTOS objects are created in init(), not here: these objects are globals
// and their constructors run before the scheduler starts.
PowerMonitor::PowerMonitor() = default;

esp_err_t PowerMonitor::readReg(uint8_t reg, uint16_t *val)
{
    uint8_t buf[2];
    esp_err_t err = i2c_master_transmit_receive(dev_, &reg, 1, buf, 2, 100);
    if (err == ESP_OK) {
        *val = ((uint16_t)buf[0] << 8) | buf[1];   // INA226 sends MSB first
    }
    return err;
}

esp_err_t PowerMonitor::writeReg(uint8_t reg, uint16_t val)
{
    uint8_t buf[3] = { reg, (uint8_t)(val >> 8), (uint8_t)(val & 0xFF) };
    return i2c_master_transmit(dev_, buf, sizeof(buf), 100);
}

esp_err_t PowerMonitor::init(I2CBus &bus)
{
    if (!bus.ready()) {
        return ESP_ERR_INVALID_STATE;
    }
    if (lock_ == nullptr) {
        lock_ = xSemaphoreCreateMutexStatic(&lockBuf_);
    }

    // Step 1: find the device. Probe the whole INA226 address range.
    int found_addr = -1;
    for (int addr = INA226_ADDR_FIRST; addr <= INA226_ADDR_LAST; addr++) {
        if (i2c_master_probe(bus.handle(), addr, 50) == ESP_OK) {
            LOGI(LOG_NORMAL, "INA226: device answered at 0x%02X", addr);
            found_addr = addr;
            break;
        }
    }

    if (found_addr < 0) {
        LOGE(LOG_HIGH, "INA226: no device in 0x40-0x4F. Check SDA/SCL, VCC, GND and pull-ups.");
        return ESP_ERR_NOT_FOUND;
    }

    i2c_device_config_t dev_cfg = {};
    dev_cfg.dev_addr_length = I2C_ADDR_BIT_LEN_7;
    dev_cfg.device_address = found_addr;
    dev_cfg.scl_speed_hz = INA226_I2C_HZ;

    esp_err_t err = i2c_master_bus_add_device(bus.handle(), &dev_cfg, &dev_);
    if (err != ESP_OK) {
        LOGE(LOG_HIGH, "INA226: add device failed: %s", esp_err_to_name(err));
        return err;
    }

    // Step 2: confirm it really is an INA226 by reading its ID registers.
    uint16_t mfr = 0, die = 0;
    err = readReg(INA226_REG_MFR_ID, &mfr);
    if (err == ESP_OK) {
        err = readReg(INA226_REG_DIE_ID, &die);
    }
    if (err != ESP_OK) {
        LOGE(LOG_HIGH, "INA226: ID read failed: %s", esp_err_to_name(err));
        return err;
    }

    LOGI(LOG_NORMAL, "INA226: manufacturer ID = 0x%04X (expect 0x5449), die ID = 0x%04X (expect 0x2260)",
             mfr, die);

    if (mfr != 0x5449) {
        LOGE(LOG_HIGH, "INA226: unexpected manufacturer ID, not talking to an INA226?");
        return ESP_ERR_INVALID_RESPONSE;
    }

    // Step 3: configure and calibrate, then read the calibration back to prove writes work.
    ESP_ERROR_CHECK_WITHOUT_ABORT(writeReg(INA226_REG_CONFIG, INA226_CONFIG_VALUE));
    ESP_ERROR_CHECK_WITHOUT_ABORT(writeReg(INA226_REG_CALIB, INA226_CAL_VALUE));

    uint16_t cal_readback = 0;
    err = readReg(INA226_REG_CALIB, &cal_readback);
    if (err != ESP_OK) {
        LOGE(LOG_HIGH, "INA226: calibration readback failed: %s", esp_err_to_name(err));
        return err;
    }

    LOGI(LOG_NORMAL, "INA226: calibration wrote 0x%04X, read back 0x%04X %s",
             INA226_CAL_VALUE, cal_readback,
             cal_readback == INA226_CAL_VALUE ? "(OK)" : "(MISMATCH)");

    return (cal_readback == INA226_CAL_VALUE) ? ESP_OK : ESP_ERR_INVALID_RESPONSE;
}

esp_err_t PowerMonitor::readSample(PowerSample *out)
{
    uint16_t shunt_raw, bus_raw, power_raw, current_raw;

    esp_err_t err = readReg(INA226_REG_SHUNT_V, &shunt_raw);
    if (err != ESP_OK) return err;
    err = readReg(INA226_REG_BUS_V, &bus_raw);
    if (err != ESP_OK) return err;
    err = readReg(INA226_REG_CURRENT, &current_raw);
    if (err != ESP_OK) return err;
    err = readReg(INA226_REG_POWER, &power_raw);
    if (err != ESP_OK) return err;

    out->shunt_mv   = (int16_t)shunt_raw * 0.0025f;                          // 2.5 uV/LSB
    out->bus_v      = bus_raw * 0.00125f;                                    // 1.25 mV/LSB
    out->current_ma = (int16_t)current_raw * (float)INA226_CURRENT_LSB_A * 1000.0f;
    out->power_mw   = power_raw * (float)INA226_POWER_LSB_W * 1000.0f;

    return ESP_OK;
}

esp_err_t PowerMonitor::start(int core, int priority, uint32_t stack_bytes)
{
    if (dev_ == nullptr) {
        return ESP_ERR_INVALID_STATE;
    }
    if (task_ != nullptr) {
        return ESP_OK;
    }

    BaseType_t ok = xTaskCreatePinnedToCore(taskEntry, "power_task", stack_bytes,
                                            this, priority, &task_, core);
    if (ok != pdPASS) {
        task_ = nullptr;
        LOGE(LOG_HIGH, "Failed to create power task!");
        return ESP_ERR_NO_MEM;
    }
    return ESP_OK;
}

void PowerMonitor::taskEntry(void *arg)
{
    static_cast<PowerMonitor *>(arg)->taskLoop();
}

void PowerMonitor::taskLoop()
{
    // Running totals live here; only the finished struct is copied under the lock.
    PowerSample state;
    TickType_t last_wake = xTaskGetTickCount();
    // At least one tick, in case CONFIG_FREERTOS_HZ is below 100.
    const TickType_t period = pdMS_TO_TICKS(POWER_SAMPLE_PERIOD_MS) > 0
                                  ? pdMS_TO_TICKS(POWER_SAMPLE_PERIOD_MS) : 1;

    while (true) {
        PowerSample reading;
        const int64_t now = esp_timer_get_time();

        if (readSample(&reading) == ESP_OK) {
            // Integrate energy with the power measured now over the time since
            // the previous good reading (rectangle rule).
            if (state.valid) {
                const double dt_s = (now - state.timestamp_us) / 1e6;
                state.energy_mj += reading.power_mw * dt_s;
            }
            state.bus_v = reading.bus_v;
            state.shunt_mv = reading.shunt_mv;
            state.current_ma = reading.current_ma;
            state.power_mw = reading.power_mw;
            state.timestamp_us = now;
            state.sample_count++;
            state.valid = true;
        } else {
            state.error_count++;
            if (state.error_count == 1 || state.error_count % 100 == 0) {
                LOGE(LOG_HIGH, "INA226 read failed (%" PRIu32 " so far)", state.error_count);
            }
        }

        xSemaphoreTake(lock_, portMAX_DELAY);
        latest_ = state;
        xSemaphoreGive(lock_);

        vTaskDelayUntil(&last_wake, period);
    }
}

PowerSample PowerMonitor::getData() const
{
    if (lock_ == nullptr) {
        return PowerSample();   // init() never ran
    }
    xSemaphoreTake(lock_, portMAX_DELAY);
    PowerSample copy = latest_;
    xSemaphoreGive(lock_);
    return copy;
}
