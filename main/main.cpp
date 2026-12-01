/*
Blink + OV7670 Camera + INA226 power monitor + TFLite Micro hand-landmark inference

Keeps the original ESP-IDF Blink Example and adds:
- Shared I2C bus (GPIO8 SDA / GPIO9 SCL) created here and handed to the camera
- INA226 communication check (address probe + manufacturer/die ID)
- INA226 bus voltage / current / power logging once per second
- OV7670 camera initialization (SCCB over the shared bus)
- Continuous QVGA RGB565 frame capture, frame buffers in external PSRAM
- Center-crop 320x240 -> 224x224, RGB565 -> RGB in [0,1], written straight
  into the TFLite Micro input tensor
- TFLite Micro inference (model bytes come from baseline_model_data.cpp)
- Per-frame timing log (camera / preprocess / model)

This file is C++ because TFLite Micro is C++. In main/CMakeLists.txt list
"main.cpp" (not main.c) and keep your model data file, e.g.:

    idf_component_register(SRCS "main.cpp" "baseline_model_data.cpp"
                           INCLUDE_DIRS ".")
*/

#include <stdio.h>
#include <inttypes.h>
#include <math.h>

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
#include "esp_task_wdt.h"

#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
// The schema header has moved between TFLite Micro releases, so use whichever
// one exists. micro_interpreter.h includes it too, so tflite::GetModel is
// available either way.
#if __has_include("tensorflow/compiler/mlir/lite/schema/schema_generated.h")
#include "tensorflow/compiler/mlir/lite/schema/schema_generated.h"
#elif __has_include("tensorflow/lite/schema/schema_generated.h")
#include "tensorflow/lite/schema/schema_generated.h"
#endif

#ifndef TFLITE_SCHEMA_VERSION
#define TFLITE_SCHEMA_VERSION 3
#endif

static const char *TAG = "example";

// --------------------------------------------------
// Model data (defined in baseline_model_data.cpp)
// --------------------------------------------------

// The symbol names come from `export_for_tflm.py --name`; the default is g_model.
// If you embed several models, give each its own name and switch it here.
extern const unsigned char g_model[];
extern const unsigned int g_model_len;

// --------------------------------------------------
// Model / benchmark settings
// --------------------------------------------------

#define MODEL_INPUT_W   224
#define MODEL_INPUT_H   224
#define MODEL_INPUT_C   3

// Tensor arena in PSRAM. 0 = take the largest free PSRAM block minus 512 KB.
// After a successful run the log prints how much was actually used; set this
// to a fixed value (a bit above it) once you know.
#define TFLM_ARENA_BYTES 0

// Switches for tracking down problems: turn one off at a time and see whether
// the camera errors ("FB-SIZE: incomplete frame") go away.
#define ENABLE_POWER_MONITOR 1   // INA226 init + once-per-second logging
#define ENABLE_INFERENCE     1   // 0 = camera-only: grab frames, no model

// Core assignment (ESP32-S3 has two). Inference gets core 1 to itself; the
// power logger, LED loop (main task) and watchdog bookkeeping stay on core 0.
// Also set menuconfig -> Camera configuration -> camera task core to core 0,
// so the camera driver does not compete with inference on core 1.
#define MODEL_TASK_CORE   1
#define HOUSEKEEPING_CORE 0

// Camera byte order for RGB565. The esp32-camera driver normally delivers the
// high byte first (RRRRRGGG GGGBBBBB). If colors look wrong (red objects look
// blue, or everything is a green/purple mess), try changing these.
#define CAM_RGB565_BIG_ENDIAN 1
#define CAM_SWAP_RED_BLUE     0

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

    led_strip_config_t strip_config = {};
    strip_config.strip_gpio_num = BLINK_GPIO;
    strip_config.max_leds = 1;

#if CONFIG_BLINK_LED_STRIP_BACKEND_RMT
    led_strip_rmt_config_t rmt_config = {};
    rmt_config.resolution_hz = 10 * 1000 * 1000;
    rmt_config.flags.with_dma = false;

    ESP_ERROR_CHECK(
        led_strip_new_rmt_device(
            &strip_config, &rmt_config, &led_strip
        )
    );

#elif CONFIG_BLINK_LED_STRIP_BACKEND_SPI
    led_strip_spi_config_t spi_config = {};
    spi_config.spi_bus = SPI2_HOST;
    spi_config.flags.with_dma = true;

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
    gpio_set_level((gpio_num_t)BLINK_GPIO, s_led_state);
}

static void configure_led(void)
{
    ESP_LOGI(TAG, "Example configured to blink GPIO LED!");

    gpio_reset_pin((gpio_num_t)BLINK_GPIO);
    gpio_set_direction((gpio_num_t)BLINK_GPIO, GPIO_MODE_OUTPUT);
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
    i2c_master_bus_config_t bus_cfg = {};
    bus_cfg.i2c_port = SHARED_I2C_PORT;
    bus_cfg.sda_io_num = (gpio_num_t)SHARED_I2C_SDA;
    bus_cfg.scl_io_num = (gpio_num_t)SHARED_I2C_SCL;
    bus_cfg.clk_source = I2C_CLK_SRC_DEFAULT;
    bus_cfg.glitch_ignore_cnt = 7;
    // Weak internal pull-ups as a fallback; external pull-ups
    // (often already on the INA226/camera modules) are better.
    bus_cfg.flags.enable_internal_pullup = true;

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

    i2c_device_config_t dev_cfg = {};
    dev_cfg.dev_addr_length = I2C_ADDR_BIT_LEN_7;
    dev_cfg.device_address = found_addr;
    dev_cfg.scl_speed_hz = INA226_I2C_HZ;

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
    // Assigned field by field (not a designated initializer): in C++ the fields
    // of camera_config_t must be initialized in declaration order, and the
    // original order here did not match.
    camera_config_t config = {};

    config.pin_pwdn = CAM_PIN_PWDN;
    config.pin_reset = CAM_PIN_RESET;

    config.pin_xclk = CAM_PIN_XCLK;

    // SDA = -1 tells the driver to use the I2C bus that was already
    // created on this port (shared with the INA226) instead of making its own.
    config.pin_sccb_sda = -1;
    config.pin_sccb_scl = -1;
    config.sccb_i2c_port = SHARED_I2C_PORT;

    config.pin_d0 = CAM_PIN_D0;
    config.pin_d1 = CAM_PIN_D1;
    config.pin_d2 = CAM_PIN_D2;
    config.pin_d3 = CAM_PIN_D3;
    config.pin_d4 = CAM_PIN_D4;
    config.pin_d5 = CAM_PIN_D5;
    config.pin_d6 = CAM_PIN_D6;
    config.pin_d7 = CAM_PIN_D7;

    config.pin_vsync = CAM_PIN_VSYNC;
    config.pin_href = CAM_PIN_HREF;
    config.pin_pclk = CAM_PIN_PCLK;

    config.xclk_freq_hz = 20000000;

    config.ledc_timer = LEDC_TIMER_0;
    config.ledc_channel = LEDC_CHANNEL_0;

    config.pixel_format = PIXFORMAT_RGB565;
    config.frame_size = FRAMESIZE_QVGA;

    // Store captured images in external PSRAM
    config.fb_location = CAMERA_FB_IN_PSRAM;

    config.fb_count = 2;
    config.grab_mode = CAMERA_GRAB_LATEST;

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
// Image preprocessing
// --------------------------------------------------

// 5- and 6-bit channel values expanded to 8 bits (bit replication) and scaled
// to [0, 1], so a full-scale channel is exactly 1.0.
static float s_lut5[32];
static float s_lut6[64];

static void init_luts(void)
{
    for (int i = 0; i < 32; i++) {
        s_lut5[i] = (float)((i << 3) | (i >> 2)) / 255.0f;
    }
    for (int i = 0; i < 64; i++) {
        s_lut6[i] = (float)((i << 2) | (i >> 4)) / 255.0f;
    }
}

// Write one normalized channel value (0..1) into element idx of the input
// tensor, quantizing if the model has an int8 input.
static inline void store_input(TfLiteTensor *t, size_t idx, float v)
{
    if (t->type == kTfLiteFloat32) {
        t->data.f[idx] = v;
    } else {
        int q = (int)lrintf(v / t->params.scale) + t->params.zero_point;
        if (q < -128) q = -128;
        if (q > 127)  q = 127;
        t->data.int8[idx] = (int8_t)q;
    }
}

// The camera frame is 320x240 but the model wants 224x224. Take the center
// 224x224 pixels (48 px off the left/right, 8 px off the top/bottom), convert
// RGB565 -> RGB in [0,1], and write it in HWC order into the model input.
// No resizing: the hand needs to fill the middle of the camera view.
// Returns false if the frame is unusable.
static bool PreprocessImage(const camera_fb_t *fb, TfLiteTensor *input)
{
    if (fb == NULL || fb->buf == NULL) {
        return false;
    }

    if (fb->format != PIXFORMAT_RGB565 ||
        fb->width < MODEL_INPUT_W || fb->height < MODEL_INPUT_H ||
        fb->len < (size_t)fb->width * fb->height * 2) {
        ESP_LOGE(TAG, "Unexpected frame: format=%d %ux%u len=%u",
                 (int)fb->format, (unsigned)fb->width, (unsigned)fb->height,
                 (unsigned)fb->len);
        return false;
    }

    const size_t x0 = (fb->width  - MODEL_INPUT_W) / 2;
    const size_t y0 = (fb->height - MODEL_INPUT_H) / 2;

    size_t out = 0;

    for (size_t y = 0; y < MODEL_INPUT_H; y++) {
        const uint8_t *row = fb->buf + ((y0 + y) * fb->width + x0) * 2;

        for (size_t x = 0; x < MODEL_INPUT_W; x++) {
            const uint8_t b0 = row[2 * x];
            const uint8_t b1 = row[2 * x + 1];

#if CAM_RGB565_BIG_ENDIAN
            const uint16_t p = ((uint16_t)b0 << 8) | b1;
#else
            const uint16_t p = ((uint16_t)b1 << 8) | b0;
#endif

            float r = s_lut5[(p >> 11) & 0x1F];
            const float g = s_lut6[(p >> 5) & 0x3F];
            float b = s_lut5[p & 0x1F];

#if CAM_SWAP_RED_BLUE
            const float tmp = r; r = b; b = tmp;
#endif

            store_input(input, out++, r);
            store_input(input, out++, g);
            store_input(input, out++, b);
        }
    }

    return true;
}

// --------------------------------------------------
// TFLite Micro setup
// --------------------------------------------------

static tflite::MicroInterpreter *s_interp = nullptr;
static TfLiteTensor *s_input = nullptr;
static TfLiteTensor *s_output = nullptr;

static float read_output(const TfLiteTensor *t, int i)
{
    if (t->type == kTfLiteFloat32) {
        return t->data.f[i];
    }
    return ((int)t->data.int8[i] - t->params.zero_point) * t->params.scale;
}

static bool model_init(void)
{
    const tflite::Model *model = tflite::GetModel(g_model);

    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "Model schema version %" PRIu32 " != supported %d",
                 (uint32_t)model->version(), TFLITE_SCHEMA_VERSION);
        return false;
    }

    ESP_LOGI(TAG, "Model: %u bytes in flash", g_model_len);

    size_t arena_size = TFLM_ARENA_BYTES;

    if (arena_size == 0) {
        const size_t headroom = 512 * 1024;
        const size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM);

        if (largest <= headroom) {
            ESP_LOGE(TAG, "Not enough free PSRAM for a tensor arena (largest block %u)",
                     (unsigned)largest);
            return false;
        }
        arena_size = (largest - headroom) & ~(size_t)15;
    }

    uint8_t *arena = (uint8_t *)heap_caps_aligned_alloc(
        16, arena_size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);

    if (arena == NULL) {
        ESP_LOGE(TAG, "Could not allocate %u-byte tensor arena in PSRAM", (unsigned)arena_size);
        return false;
    }

    // This version of esp-tflite-micro has no AllOpsResolver, so the ops are
    // registered by hand. Registering an op the model never uses only costs a
    // little flash. If AllocateTensors() fails with "Didn't find op for builtin
    // opcode 'X'", add the matching resolver.AddX() here (and raise the
    // template number if you pass it). export_for_tflm.py prints the exact list.
    static tflite::MicroMutableOpResolver<32> resolver;
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddFullyConnected();
    resolver.AddAdd();
    resolver.AddSub();
    resolver.AddMul();
    resolver.AddPrelu();
    resolver.AddRelu();
    resolver.AddRelu6();
    resolver.AddLogistic();
    resolver.AddHardSwish();
    resolver.AddMaxPool2D();
    resolver.AddAveragePool2D();
    resolver.AddPad();
    resolver.AddReshape();
    resolver.AddConcatenation();
    resolver.AddMean();
    resolver.AddGather();
    resolver.AddDequantize();
    resolver.AddQuantize();
    resolver.AddResizeBilinear();
    resolver.AddSoftmax();
    resolver.AddTranspose();
    resolver.AddSlice();
    resolver.AddStridedSlice();
    static tflite::MicroInterpreter interpreter(model, resolver, arena, arena_size);
    s_interp = &interpreter;

    if (s_interp->AllocateTensors() != kTfLiteOk) {
        // The TFLM log lines just above name the op or tensor that failed.
        ESP_LOGE(TAG, "AllocateTensors() failed (arena %u bytes)", (unsigned)arena_size);
        return false;
    }

    ESP_LOGI(TAG, "Tensor arena: %u bytes used of %u",
             (unsigned)s_interp->arena_used_bytes(), (unsigned)arena_size);

    s_input = s_interp->input(0);
    s_output = s_interp->output(0);

    const bool dims_ok =
        s_input->dims->size == 4 &&
        s_input->dims->data[0] == 1 &&
        s_input->dims->data[1] == MODEL_INPUT_H &&
        s_input->dims->data[2] == MODEL_INPUT_W &&
        s_input->dims->data[3] == MODEL_INPUT_C;

    if (!dims_ok) {
        ESP_LOGE(TAG, "Unexpected input shape (rank %d); expected [1,%d,%d,%d]",
                 s_input->dims->size, MODEL_INPUT_H, MODEL_INPUT_W, MODEL_INPUT_C);
        return false;
    }

    if (s_input->type != kTfLiteFloat32 && s_input->type != kTfLiteInt8) {
        ESP_LOGE(TAG, "Unsupported input type %d (only float32 and int8 handled)",
                 (int)s_input->type);
        return false;
    }

    if (s_output->type != kTfLiteFloat32 && s_output->type != kTfLiteInt8) {
        ESP_LOGE(TAG, "Unsupported output type %d (only float32 and int8 handled)",
                 (int)s_output->type);
        return false;
    }

    ESP_LOGI(TAG, "Input type %d, output type %d, output bytes %u (expect 42 float values = 168 bytes)",
             (int)s_input->type, (int)s_output->type, (unsigned)s_output->bytes);

    return true;
}

// --------------------------------------------------
// Camera + model task
// --------------------------------------------------

static void model_task(void *pvParameters)
{
    uint32_t camFailures = 0;
    uint32_t modelFailures = 0;

    init_luts();

#if ENABLE_INFERENCE
    if (!model_init()) {
        ESP_LOGE(TAG, "Model setup failed. Inference disabled.");
        vTaskDelete(NULL);
        return;
    }
#else
    ESP_LOGW(TAG, "ENABLE_INFERENCE is 0: camera-only mode, no model will run");
    uint32_t frames = 0;
#endif

    while (1)
    {
        int64_t cam_start_time = esp_timer_get_time();
        camera_fb_t *fb = esp_camera_fb_get();

        if (fb == NULL) {
            camFailures++;
            if (camFailures == 1 || camFailures % 100 == 0) {
                ESP_LOGW(TAG, "Camera frame grab failed (%" PRIu32 " so far)", camFailures);
            }
            // Never spin here: without a delay a dead camera makes this loop
            // hog the CPU and can trip the task watchdog.
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }

        // Includes any wait for a new frame, so it is not pure camera work.
        int64_t elapsedCamTime = esp_timer_get_time() - cam_start_time;

#if !ENABLE_INFERENCE
        esp_camera_fb_return(fb);
        frames++;
        if (frames % 30 == 0) {
            ESP_LOGI(TAG, "Camera-only: %" PRIu32 " frames OK, last grab %.1f ms, "
                          "grab failures %" PRIu32,
                     frames, elapsedCamTime / 1000.0, camFailures);
        }
        vTaskDelay(1);
        continue;
#endif

        // Crop the frame to 224x224 and write it into the model input tensor
        int64_t pre_start_time = esp_timer_get_time();
        bool pre_ok = PreprocessImage(fb, s_input);
        int64_t elapsedPreTime = esp_timer_get_time() - pre_start_time;

        // Give the buffer back right away so the camera driver can reuse it
        // while the (slow) inference runs.
        esp_camera_fb_return(fb);

        if (!pre_ok) {
            modelFailures++;
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }

        // Model inference
        ESP_LOGI(TAG, "Frame captured and preprocessed (%.1f ms). Running inference, "
                      "this can take a long time in FP32...", elapsedPreTime / 1000.0);
        int64_t model_start_time = esp_timer_get_time();
        TfLiteStatus status = s_interp->Invoke();
        int64_t elapsedModelTime = esp_timer_get_time() - model_start_time;

        if (status != kTfLiteOk) {
            modelFailures++;
        }

        ESP_LOGI(TAG,
                 "Elapsed Cam Time: %.1f ms | Preprocess: %.1f ms | Elapsed Model Time: %.1f ms | "
                 "Camera Failures: %" PRIu32 " | Model Failures: %" PRIu32
                 " | Out[0..1]: %.2f %.2f",
                 elapsedCamTime / 1000.0, elapsedPreTime / 1000.0,
                 elapsedModelTime / 1000.0, camFailures, modelFailures,
                 read_output(s_output, 0), read_output(s_output, 1));

        // Let lower-priority tasks run between frames.
        vTaskDelay(1);
    }
}

// --------------------------------------------------
// Main application
// --------------------------------------------------

extern "C" void app_main(void)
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
    if (ENABLE_POWER_MONITOR && i2c_ok) {
        if (ina226_init() == ESP_OK) {
            BaseType_t ok = xTaskCreatePinnedToCore(power_task, "power_task", 4096, NULL, 4, NULL, HOUSEKEEPING_CORE);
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

        // TFLite Micro needs far more stack than the original 4 KB.
        BaseType_t task_created = xTaskCreatePinnedToCore(
            model_task,
            "model_task",
            16384,
            NULL,
            5,
            NULL,
            MODEL_TASK_CORE
        );

        if (task_created != pdPASS) {
            ESP_LOGE(TAG, "Failed to create model task!");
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