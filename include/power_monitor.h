#pragma once

#include <stdint.h>

#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "driver/i2c_master.h"
#include "esp_err.h"

class I2CBus;

// --------------------------------------------------
// INA226 settings
// --------------------------------------------------

#define INA226_ADDR_FIRST      0x40   // A0 = A1 = GND
#define INA226_ADDR_LAST       0x4F   // all other address-pin combinations
#define INA226_I2C_HZ          100000

#define INA226_REG_CONFIG      0x00
#define INA226_REG_SHUNT_V     0x01   // 2.5 uV / LSB, signed
#define INA226_REG_BUS_V       0x02   // 1.25 mV / LSB, unsigned
#define INA226_REG_POWER       0x03   // 25 * current LSB
#define INA226_REG_CURRENT     0x04   // current LSB, signed
#define INA226_REG_CALIB       0x05
#define INA226_REG_MFR_ID      0xFE   // expect 0x5449 ("TI")
#define INA226_REG_DIE_ID      0xFF   // expect 0x2260

// 0x4327 = 4 samples averaged, 1.1 ms conversions (bus + shunt), continuous.
// New result every 4 * (1.1 + 1.1) = 8.8 ms, so a 10 ms poll always sees
// fresh data. (The old 0x4527 averaged 16 -> 35 ms per result, too slow for
// 10 ms sampling.) More averaging = less noise but slower updates.
#define INA226_CONFIG_VALUE    0x4327

// Most INA226 breakout boards use a 0.1 ohm shunt (marked "R100").
// CHECK YOUR MODULE: if the resistor is different, change this.
#define INA226_SHUNT_OHMS      0.1
// 50 uA/LSB -> max measurable current = 50 uA * 32768 = 1.64 A
#define INA226_CURRENT_LSB_A   0.00005
// CAL = 0.00512 / (Current_LSB * R_shunt)  -> 1024 for the values above
#define INA226_CAL_VALUE       ((uint16_t)(0.00512 / (INA226_CURRENT_LSB_A * INA226_SHUNT_OHMS) + 0.5))
#define INA226_POWER_LSB_W     (25.0 * INA226_CURRENT_LSB_A)

// How often the background task reads the INA226.
#define POWER_SAMPLE_PERIOD_MS 10

// One reading plus running totals.
struct PowerSample {
    float bus_v = 0;
    float shunt_mv = 0;
    float current_ma = 0;
    float power_mw = 0;

    double energy_mj = 0;       // energy integrated since start(), in mJ
    int64_t timestamp_us = 0;   // esp_timer time of this reading
    uint32_t sample_count = 0;  // successful reads since start()
    uint32_t error_count = 0;   // failed reads since start()
    bool valid = false;         // false until the first good read
};

// INA226 power monitor. init() finds and configures the chip, start() spawns
// a task that samples every POWER_SAMPLE_PERIOD_MS and integrates energy.
// getData() returns a copy of the latest sample from any task.
//
// Energy for a stretch of work: take getData().energy_mj before and after,
// subtract. Resolution is one sample period (10 ms).
class PowerMonitor {
public:
    PowerMonitor();

    esp_err_t init(I2CBus &bus);
    esp_err_t start(int core, int priority, uint32_t stack_bytes);

    bool running() const { return task_ != nullptr; }

    // Thread-safe copy of the latest sample.
    PowerSample getData() const;

private:
    static void taskEntry(void *arg);
    void taskLoop();

    esp_err_t readReg(uint8_t reg, uint16_t *val);
    esp_err_t writeReg(uint8_t reg, uint16_t val);
    esp_err_t readSample(PowerSample *out);

    i2c_master_dev_handle_t dev_ = nullptr;
    TaskHandle_t task_ = nullptr;

    mutable SemaphoreHandle_t lock_ = nullptr;
    StaticSemaphore_t lockBuf_;
    PowerSample latest_;
};
