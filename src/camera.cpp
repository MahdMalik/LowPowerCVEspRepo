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
        const int v = (i << 3) | (i >> 2);
        lut5_[i] = v / 255.0f;
        lut5i8_[i] = (int8_t)(v ^ 0x80);
    }
    for (int i = 0; i < 64; i++) {
        const int v = (i << 2) | (i >> 4);
        lut6_[i] = v / 255.0f;
        lut6i8_[i] = (int8_t)(v ^ 0x80);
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

// The camera frame is 320x240. Every model input size sees the same view:
// the center CAM_CROP_DIM x CAM_CROP_DIM square (capped at the frame size),
// scaled to the requested W x H by area averaging: each output pixel is the
// mean of the source pixels its box covers (2-3 x 2-3 pixels for 224 -> 96),
// which averages sensor noise away and avoids aliasing, like the smooth
// resize used for the eval images. At 224 with a 224 crop every box is one
// pixel, so it is an exact 1:1 copy.
bool Camera::frameUsable(size_t out_w, size_t out_h) const
{
    if (fb_ == nullptr || fb_->buf == nullptr) {
        return false;
    }
    if (fb_->format != PIXFORMAT_RGB565 || out_w == 0 || out_h == 0 ||
        out_w > CAM_MAX_OUT_DIM || out_h > CAM_MAX_OUT_DIM ||
        fb_->len < (size_t)fb_->width * fb_->height * 2) {
        LOGE(LOG_HIGH, "Unexpected frame or size: format=%d %ux%u len=%u, wanted %ux%u",
                 (int)fb_->format, (unsigned)fb_->width, (unsigned)fb_->height,
                 (unsigned)fb_->len, (unsigned)out_w, (unsigned)out_h);
        return false;
    }
    return true;
}

// Box edges in frame pixels: output column x covers source columns
// xs[x] .. xs[x + 1] - 1, output row y covers rows ys[y] .. ys[y + 1] - 1.
// xs and ys hold out_w + 1 and out_h + 1 entries. Every box is at least one
// pixel wide (when upscaling, neighbouring boxes repeat a pixel).
void Camera::cropMap(size_t out_w, size_t out_h, uint16_t *xs, uint16_t *ys) const
{
    size_t crop = CAM_CROP_DIM;
    if (crop > fb_->width)  crop = fb_->width;
    if (crop > fb_->height) crop = fb_->height;
    const size_t x0 = (fb_->width  - crop) / 2;
    const size_t y0 = (fb_->height - crop) / 2;
    for (size_t x = 0; x <= out_w; x++) {
        xs[x] = (uint16_t)(x0 + x * crop / out_w);
    }
    for (size_t y = 0; y <= out_h; y++) {
        ys[y] = (uint16_t)(y0 + y * crop / out_h);
    }
}

static inline uint16_t rgb565_at(const uint8_t *row, size_t x)
{
#if CAM_RGB565_BIG_ENDIAN
    return ((uint16_t)row[2 * x] << 8) | row[2 * x + 1];
#else
    return ((uint16_t)row[2 * x + 1] << 8) | row[2 * x];
#endif
}

// One output row as 8-bit RGB (out_w * 3 bytes). 5/6-bit channels are
// expanded to 8 bits by bit replication (31 -> 255) before averaging.
void Camera::scaleRow(size_t oy, size_t out_w, const uint16_t *xs, const uint16_t *ys,
                      uint8_t *dst) const
{
    size_t ya = ys[oy], yb = ys[oy + 1];
    if (yb <= ya) yb = ya + 1;
    for (size_t ox = 0; ox < out_w; ox++) {
        size_t xa = xs[ox], xb = xs[ox + 1];
        if (xb <= xa) xb = xa + 1;
        uint32_t sr = 0, sg = 0, sb = 0;
        for (size_t y = ya; y < yb; y++) {
            const uint8_t *row = fb_->buf + y * fb_->width * 2;
            for (size_t x = xa; x < xb; x++) {
                const uint16_t p = rgb565_at(row, x);
                const uint32_t r5 = (p >> 11) & 0x1F, g6 = (p >> 5) & 0x3F, b5 = p & 0x1F;
                sr += (r5 << 3) | (r5 >> 2);
                sg += (g6 << 2) | (g6 >> 4);
                sb += (b5 << 3) | (b5 >> 2);
            }
        }
        const uint32_t n = (uint32_t)((yb - ya) * (xb - xa));
        uint8_t r = (uint8_t)((sr + n / 2) / n);
        const uint8_t g = (uint8_t)((sg + n / 2) / n);
        uint8_t b = (uint8_t)((sb + n / 2) / n);
#if CAM_SWAP_RED_BLUE
        const uint8_t tmp = r; r = b; b = tmp;
#endif
        *dst++ = r;
        *dst++ = g;
        *dst++ = b;
    }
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
    uint16_t xs[CAM_MAX_OUT_DIM + 1], ys[CAM_MAX_OUT_DIM + 1];
    cropMap(out_w, out_h, xs, ys);

    uint8_t line[CAM_MAX_OUT_DIM * 3];
    size_t out = 0;
    for (size_t y = 0; y < out_h; y++) {
        scaleRow(y, out_w, xs, ys, line);
        if (input->type == kTfLiteInt8) {
            // Model checks at setup that byte b maps to exactly b - 128 (b ^ 0x80).
            int8_t *dst = input->data.int8 + out;
            for (size_t i = 0; i < out_w * 3; i++) {
                dst[i] = (int8_t)(line[i] ^ 0x80);
            }
            out += out_w * 3;
        } else {
            for (size_t i = 0; i < out_w * 3; i++) {
                store_input(input, out++, line[i] / 255.0f);
            }
        }
    }
    return true;
}

bool Camera::copyCropRgb888(uint8_t *dst, size_t out_w, size_t out_h) const
{
    if (dst == nullptr || !frameUsable(out_w, out_h)) {
        return false;
    }
    uint16_t xs[CAM_MAX_OUT_DIM + 1], ys[CAM_MAX_OUT_DIM + 1];
    cropMap(out_w, out_h, xs, ys);

    for (size_t y = 0; y < out_h; y++) {
        scaleRow(y, out_w, xs, ys, dst + y * out_w * 3);
    }
    return true;
}
