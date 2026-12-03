#include "camera.h"

#include <inttypes.h>
#include <math.h>

#include "esp_log.h"
#include "logger.h"
#include "esp_timer.h"
#include "tensorflow/lite/micro/micro_interpreter.h"

#include "i2c_bus.h"

static const char *TAG = "camera";

Camera::Camera()
{
    for (int i = 0; i < 32; i++) {
        lut5_[i] = (float)((i << 3) | (i >> 2)) / 255.0f;
    }
    for (int i = 0; i < 64; i++) {
        lut6_[i] = (float)((i << 2) | (i >> 4)) / 255.0f;
    }
}

esp_err_t Camera::init(I2CBus &bus)
{
    if (!bus.ready()) {
        return ESP_ERR_INVALID_STATE;
    }

    // Assigned field by field (not a designated initializer): in C++ the fields
    // of camera_config_t must be initialized in declaration order.
    camera_config_t config = {};

    config.pin_pwdn = CAM_PIN_PWDN;
    config.pin_reset = CAM_PIN_RESET;
    config.pin_xclk = CAM_PIN_XCLK;

    // SDA = -1 tells the driver to use the I2C bus that was already
    // created on this port (shared with the INA226) instead of making its own.
    config.pin_sccb_sda = -1;
    config.pin_sccb_scl = -1;
    config.sccb_i2c_port = bus.port();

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

    config.xclk_freq_hz = CAM_XCLK_HZ;
    config.ledc_timer = LEDC_TIMER_0;
    config.ledc_channel = LEDC_CHANNEL_0;

    config.pixel_format = CAM_PIXFORMAT;
    config.frame_size = CAM_FRAMESIZE;

    // Store captured images in external PSRAM
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.fb_count = CAM_FB_COUNT;
    config.grab_mode = CAMERA_GRAB_LATEST;

    LOGI(LOG_NORMAL, "Initializing OV7670...");

    esp_err_t err = esp_camera_init(&config);
    if (err != ESP_OK) {
        LOGE(LOG_HIGH, "Camera initialization failed: %s", esp_err_to_name(err));
        return err;
    }

    initialized_ = true;
    LOGI(LOG_NORMAL, "Camera initialized successfully!");
    return ESP_OK;
}

bool Camera::getFrame()
{
    releaseFrame();

    const int64_t start = esp_timer_get_time();
    fb_ = esp_camera_fb_get();
    lastGrabUs_ = esp_timer_get_time() - start;

    if (fb_ == nullptr) {
        failures_++;
        if (failures_ == 1 || failures_ % 100 == 0) {
            LOGW(LOG_NORMAL, "Camera frame grab failed (%" PRIu32 " so far)", failures_);
        }
        return false;
    }
    return true;
}

float Camera::measureFps()
{
    if (!getFrame()) {
        return 0;
    }
    const int64_t t1 = (int64_t)fb_->timestamp.tv_sec * 1000000 + fb_->timestamp.tv_usec;
    if (!getFrame()) {
        return 0;
    }
    const int64_t t2 = (int64_t)fb_->timestamp.tv_sec * 1000000 + fb_->timestamp.tv_usec;
    releaseFrame();
    return t2 > t1 ? 1e6f / (float)(t2 - t1) : 0;
}

void Camera::releaseFrame()
{
    if (fb_ != nullptr) {
        esp_camera_fb_return(fb_);
        fb_ = nullptr;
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

// The camera frame is 320x240 but the model wants e.g. 224x224. Take the
// center HxW pixels, convert RGB565 -> RGB in [0,1], and write it in HWC order
// into the model input. No resizing: the hand needs to fill the middle of the
// camera view.
bool Camera::frameUsable(size_t out_w, size_t out_h) const
{
    if (fb_ == nullptr || fb_->buf == nullptr) {
        return false;
    }
    if (fb_->format != PIXFORMAT_RGB565 ||
        fb_->width < out_w || fb_->height < out_h ||
        fb_->len < (size_t)fb_->width * fb_->height * 2) {
        LOGE(LOG_HIGH, "Unexpected frame: format=%d %ux%u len=%u",
                 (int)fb_->format, (unsigned)fb_->width, (unsigned)fb_->height,
                 (unsigned)fb_->len);
        return false;
    }
    return true;
}

bool Camera::preprocess(TfLiteTensor *input) const
{
    if (input == nullptr) {
        return false;
    }

    // Input tensor is [1, H, W, 3]
    const size_t out_h = (size_t)input->dims->data[1];
    const size_t out_w = (size_t)input->dims->data[2];

    if (!frameUsable(out_w, out_h)) {
        return false;
    }

    const size_t x0 = (fb_->width  - out_w) / 2;
    const size_t y0 = (fb_->height - out_h) / 2;

    size_t out = 0;

    for (size_t y = 0; y < out_h; y++) {
        const uint8_t *row = fb_->buf + ((y0 + y) * fb_->width + x0) * 2;

        for (size_t x = 0; x < out_w; x++) {
            const uint8_t b0 = row[2 * x];
            const uint8_t b1 = row[2 * x + 1];

#if CAM_RGB565_BIG_ENDIAN
            const uint16_t p = ((uint16_t)b0 << 8) | b1;
#else
            const uint16_t p = ((uint16_t)b1 << 8) | b0;
#endif

            float r = lut5_[(p >> 11) & 0x1F];
            const float g = lut6_[(p >> 5) & 0x3F];
            float b = lut5_[p & 0x1F];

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

bool Camera::copyCropRgb888(uint8_t *dst, size_t out_w, size_t out_h) const
{
    if (dst == nullptr || !frameUsable(out_w, out_h)) {
        return false;
    }

    const size_t x0 = (fb_->width  - out_w) / 2;
    const size_t y0 = (fb_->height - out_h) / 2;

    for (size_t y = 0; y < out_h; y++) {
        const uint8_t *row = fb_->buf + ((y0 + y) * fb_->width + x0) * 2;

        for (size_t x = 0; x < out_w; x++) {
#if CAM_RGB565_BIG_ENDIAN
            const uint16_t p = ((uint16_t)row[2 * x] << 8) | row[2 * x + 1];
#else
            const uint16_t p = ((uint16_t)row[2 * x + 1] << 8) | row[2 * x];
#endif
            // Expand 5/6-bit channels to 8 bits by bit replication, same as
            // the model input (so 31 -> 255, not 248).
            const uint8_t r5 = (p >> 11) & 0x1F, g6 = (p >> 5) & 0x3F, b5 = p & 0x1F;
            uint8_t r = (r5 << 3) | (r5 >> 2);
            const uint8_t g = (g6 << 2) | (g6 >> 4);
            uint8_t b = (b5 << 3) | (b5 >> 2);
#if CAM_SWAP_RED_BLUE
            const uint8_t tmp = r; r = b; b = tmp;
#endif
            *dst++ = r;
            *dst++ = g;
            *dst++ = b;
        }
    }
    return true;
}
