#pragma once

#include <stdint.h>

#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "driver/i2c_master.h"
#include "esp_err.h"
#include "esp_timer.h"

class I2CBus;

// --------------------------------------------------
// INA226 settings
// --------------------------------------------------

#define INA226_ADDR_FIRST      0x40   // A0 = A1 = GND
#define INA226_ADDR_LAST       0x4F   // all other address-pin combinations
// 400 kHz (I2C fast mode) so one register read takes ~0.15 ms and a 1 kHz
// sample rate fits. Only this device runs at this speed; the camera's SCCB
// keeps its own. If read errors appear, the pull-ups are too weak for 400 kHz:
// add 2.2-4.7 kohm pull-ups or drop back to 100000 (and POWER_SAMPLE_PERIOD_US
// to 5000 or more).
#define INA226_I2C_HZ          400000

#define INA226_REG_CONFIG      0x00
#define INA226_REG_SHUNT_V     0x01   // 2.5 uV / LSB, signed
#define INA226_REG_BUS_V       0x02   // 1.25 mV / LSB, unsigned
#define INA226_REG_POWER       0x03   // 25 * current LSB
#define INA226_REG_CURRENT     0x04   // current LSB, signed
#define INA226_REG_CALIB       0x05
#define INA226_REG_MFR_ID      0xFE   // expect 0x5449 ("TI")
#define INA226_REG_DIE_ID      0xFF   // expect 0x2260

// 0x409F = no averaging, bus conversion 332 us, shunt conversion 588 us,
// continuous. New result every 0.92 ms, so a 1 ms poll always sees fresh
// data. Each sample is noisier than with averaging, but the window average
// is over ~1000 samples per second, which more than makes up for it.
// (Was 0x4327: 4 averaged, 1.1 ms conversions -> 8.8 ms, for 10 ms polling.)
#define INA226_CONFIG_VALUE    0x409F

// Most INA226 breakout boards use a 0.1 ohm shunt (marked "R100").
// CHECK YOUR MODULE: if the resistor is different, change this.
#define INA226_SHUNT_OHMS      0.1
// 50 uA/LSB -> max measurable current = 50 uA * 32768 = 1.64 A
#define INA226_CURRENT_LSB_A   0.00005
// CAL = 0.00512 / (Current_LSB * R_shunt)  -> 1024 for the values above
#define INA226_CAL_VALUE       ((uint16_t)(0.00512 / (INA226_CURRENT_LSB_A * INA226_SHUNT_OHMS) + 0.5))
#define INA226_POWER_LSB_W     (25.0 * INA226_CURRENT_LSB_A)

// How often the INA226 is read while a window is open (1 kHz). A periodic
// esp_timer wakes the power task; the timer only runs inside a window, so
// nothing fires before or after inference.
#define POWER_SAMPLE_PERIOD_US 1000
// Each sample reads only the current register (one I2C transaction). The bus
// voltage barely moves, so it is read at the window start and then every
// this many samples. Power = |current| x bus voltage.
#define POWER_BUS_V_EVERY      20

// One reading.
struct PowerSample {
    float bus_v = 0;
    float shunt_mv = 0;
    float current_ma = 0;
    float power_mw = 0;

    int64_t timestamp_us = 0;   // esp_timer time of this reading
    uint32_t sample_count = 0;  // successful reads since start()
    uint32_t error_count = 0;   // failed reads since start()
    bool valid = false;         // false until the first good read
};

// Power over one recording window (startWindow() .. stopWindow()).
struct PowerWindow {
    bool valid = false;         // false if no sample landed in the window
    float avg_power_mw = 0;     // mean of the samples taken in the window
    double energy_mj = 0;       // trapezoidal integral of power over the window
    int64_t duration_us = 0;    // stopWindow() time - startWindow() time
    uint32_t samples = 0;
};

// INA226 power monitor. init() finds and configures the chip, start() spawns
// the sampling task.
//
// Power is only read while a window is open: startWindow() starts a 1 kHz
// timer that wakes the task for each read, stopWindow() stops it. The
// window's energy is the trapezoidal integral of those samples; the edges
// (window start -> first sample, last sample -> window end) use the nearest
// sample's power, so the whole window is covered. Between windows the task
// sleeps and the I2C bus is quiet.
class PowerMonitor {
public:
    PowerMonitor();

    esp_err_t init(I2CBus &bus);
    esp_err_t start(int core, int priority, uint32_t stack_bytes);

    bool running() const { return task_ != nullptr; }

    // Thread-safe copy of the latest sample (taken during the last window).
    PowerSample getData() const;

    // Begin / end a recording window. Call from one task at a time (the
    // Model's worker does, around each inference).
    void startWindow();
    PowerWindow stopWindow();

private:
    static void taskEntry(void *arg);
    static void timerCallback(void *arg);
    void taskLoop();

    esp_err_t readReg(uint8_t reg, uint16_t *val);
    esp_err_t writeReg(uint8_t reg, uint16_t val);
    esp_err_t readSample(PowerSample *out);

    i2c_master_dev_handle_t dev_ = nullptr;
    TaskHandle_t task_ = nullptr;
    esp_timer_handle_t timer_ = nullptr;

    mutable SemaphoreHandle_t lock_ = nullptr;
    StaticSemaphore_t lockBuf_;
    PowerSample latest_;

    // Window state, guarded by lock_.
    bool recording_ = false;
    int64_t winStartUs_ = 0;
    int64_t winLastUs_ = 0;
    float winLastMw_ = 0;
    double winSumMw_ = 0;
    double winEnergyMj_ = 0;
    uint32_t winCount_ = 0;
};
