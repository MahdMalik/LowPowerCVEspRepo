#pragma once

#include <stdint.h>

#include "esp_camera.h"
#include "esp_err.h"

class I2CBus;
#include "tensorflow/lite/micro/micro_interpreter.h"   // TfLiteTensor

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

// SDA/SCL (GPIO8/GPIO9) are on the shared bus, see i2c_bus.h.

// RESET and PWDN are not connected
#define CAM_PIN_RESET -1
#define CAM_PIN_PWDN  -1

#define CAM_XCLK_HZ     12000000
#define CAM_PIXFORMAT   PIXFORMAT_RGB565
// QVGA only: this OV7670 driver's QQVGA mode delivers incomplete frames
// ("FB-SIZE: incomplete frame"), so smaller model inputs are scaled down
// from the QVGA frame instead.
#define CAM_FRAMESIZE   FRAMESIZE_QVGA   // 320x240
// Every model input size (and GET_CAMERA_FRAME) shows this center square of
// the frame, scaled to the input size. Same view for 96, 128, 160 and 224.
#define CAM_CROP_DIM    224
// Largest output width/height preprocess() and copyCropRgb888() accept.
#define CAM_MAX_OUT_DIM 320
#define CAM_FB_COUNT    2

// Camera byte order for RGB565. The esp32-camera driver normally delivers the
// high byte first (RRRRRGGG GGGBBBBB). If colors look wrong (red objects look
// blue, or everything is a green/purple mess), try changing these.
#define CAM_RGB565_BIG_ENDIAN 1
#define CAM_SWAP_RED_BLUE     0

// OV7670 camera. Frames are owned by the driver: getFrame() holds one,
// releaseFrame() hands it back. Only CAM_FB_COUNT frames exist, so release
// as soon as you are done with it.
//
// Not thread-safe: use from one task (the Model does this under its lock).
class Camera {
public:
    Camera();

    // The I2C bus must already be up; the driver attaches to it for SCCB.
    esp_err_t init(I2CBus &bus);
    bool ready() const { return initialized_; }

    // Grabs the latest frame and keeps it as frame(). Releases any frame still
    // held. Returns false (and counts a failure) if the driver gave nothing.
    bool getFrame();
    void releaseFrame();

    const camera_fb_t *frame() const { return fb_; }
    int64_t lastGrabUs() const { return lastGrabUs_; }   // includes waiting for a frame
    uint32_t failures() const { return failures_; }

    // Frames per second the camera is delivering right now: grabs two
    // frames back to back and uses the driver's timestamps. Dropped frames
    // lower it (it is the rate usable frames arrive). 0 on failure.
    // Releases any held frame.
    float measureFps();

    // Takes the center CAM_CROP_DIM square of the held frame scaled to the
    // tensor's HxW (area averaging), converts RGB565 -> RGB
    // in [0,1] (quantized if the tensor is int8) and writes it HWC into the
    // tensor. Returns false if there is no frame or it is unusable.
    bool preprocess(TfLiteTensor *input) const;

    // Same crop and scaling, as 8-bit RGB (3 bytes per pixel, row by row) into
    // dst, which must hold out_w * out_h * 3 bytes. For sending to the website.
    bool copyCropRgb888(uint8_t *dst, size_t out_w, size_t out_h) const;

private:
    bool frameUsable(size_t out_w, size_t out_h) const;
    void cropMap(size_t out_w, size_t out_h, uint16_t *xs, uint16_t *ys) const;
    void scaleRow(size_t oy, size_t out_w, const uint16_t *xs, const uint16_t *ys,
                  uint8_t *dst) const;

    bool initialized_ = false;
    camera_fb_t *fb_ = nullptr;
    int64_t lastGrabUs_ = 0;
    uint32_t failures_ = 0;

    // 5- and 6-bit channel values expanded to 8 bits and scaled to [0, 1].
    float lut5_[32];
    float lut6_[64];
    // Same channels as int8 model input: (8-bit value) ^ 0x80. Valid because
    // Model checks at setup that its int8 input is scale 1/255, zero point -128.
    int8_t lut5i8_[32];
    int8_t lut6i8_[64];
};
