#include "message_handler.h"

#include <inttypes.h>

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "logger.h"
#include "esp_timer.h"

#include "camera.h"
#include "msgpack_lite.h"
#include "wifi_connection.h"

static const char *TAG = "msg";

MessageHandler::MessageHandler(WifiConnection &wifi, Camera &camera, Model &model)
    : wifi_(wifi), camera_(camera), model_(model)
{
}

esp_err_t MessageHandler::init()
{
    if (tx_ != nullptr) {
        return ESP_OK;
    }
    tx_ = (uint8_t *)heap_caps_malloc(MSG_TX_BUFFER_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (tx_ == nullptr) {
        LOGE(LOG_HIGH, "Could not allocate the %u-byte send buffer in PSRAM",
                 (unsigned)MSG_TX_BUFFER_BYTES);
        return ESP_ERR_NO_MEM;
    }
    return ESP_OK;
}

void MessageHandler::waitAndHandle()
{
    WsMessage msg;
    if (!wifi_.receive(&msg)) {
        return;
    }

    uint32_t type = 0;
    if (!msgpack_map_get_uint(msg.data, msg.len, "t", &type)) {
        LOGW(LOG_NORMAL, "fd %d: %u-byte message is not a MessagePack map with an integer \"t\"",
                 msg.fd, (unsigned)msg.len);
        return;
    }

    switch (type) {
    case MSG_GET_CAMERA_FRAME:
        LOGI(LOG_LOW, "fd %d: GET_CAMERA_FRAME", msg.fd);
        handleGetCameraFrame(msg.fd);
        break;
    case MSG_GET_MODEL_INFERENCE:
        LOGI(LOG_LOW, "fd %d: GET_MODEL_INFERENCE", msg.fd);
        handleGetModelInference(msg.fd);
        break;
    default:
        LOGW(LOG_NORMAL, "fd %d: unknown message type %" PRIu32, msg.fd, type);
        break;
    }
}

// Capture -> crop to RGB888 -> CAMERA_FRAME.
void MessageHandler::handleGetCameraFrame(int fd)
{
    if (!camera_.ready()) {
        LOGW(LOG_NORMAL, "Camera is not initialized; no reply");
        return;
    }
    if (!camera_.getFrame()) {
        LOGW(LOG_NORMAL, "Camera gave no frame; no reply");
        return;
    }

    MsgPackWriter w(tx_, MSG_TX_BUFFER_BYTES);
    w.map(4);
    w.str("t");   w.uint(MSG_CAMERA_FRAME);
    w.str("dim"); w.uint(MSG_IMAGE_DIM);
    w.str("fmt"); w.str(MSG_IMAGE_FMT);
    w.str("img");
    uint8_t *img = w.binReserve(MSG_IMAGE_BYTES);

    const int64_t t0 = esp_timer_get_time();
    const bool ok = img != nullptr && camera_.copyCropRgb888(img, MSG_IMAGE_DIM, MSG_IMAGE_DIM);
    const int64_t copy_us = esp_timer_get_time() - t0;
    camera_.releaseFrame();

    if (!ok || !w.ok()) {
        LOGW(LOG_NORMAL, "Could not build CAMERA_FRAME; no reply");
        return;
    }

    LOGI(LOG_NORMAL, "Camera frame %dx%d | Cam: %.1f ms | Crop: %.1f ms | Cam fails: %" PRIu32,
             MSG_IMAGE_DIM, MSG_IMAGE_DIM, camera_.lastGrabUs() / 1000.0, copy_us / 1000.0,
             camera_.failures());
    send(fd, w.size(), "CAMERA_FRAME");
}

// Capture -> crop to RGB888 (for the website) -> preprocess + Invoke (core 1)
// -> MODEL_INFERENCE.
void MessageHandler::handleGetModelInference(int fd)
{
    if (!model_.ready()) {
        LOGW(LOG_NORMAL, "Model is not loaded (ENABLE_INFERENCE off or setup failed); no reply");
        return;
    }
    if (!camera_.getFrame()) {
        LOGW(LOG_NORMAL, "Camera gave no frame; no reply");
        return;
    }

    MsgPackWriter w(tx_, MSG_TX_BUFFER_BYTES);
    w.map(5);
    w.str("t");   w.uint(MSG_MODEL_INFERENCE);
    w.str("dim"); w.uint(MSG_IMAGE_DIM);
    w.str("fmt"); w.str(MSG_IMAGE_FMT);
    w.str("img");
    uint8_t *img = w.binReserve(MSG_IMAGE_BYTES);

    // Copy the image before the model runs: runOnHeldFrame() hands the frame
    // back to the camera driver as soon as it is preprocessed.
    if (img == nullptr || !camera_.copyCropRgb888(img, MSG_IMAGE_DIM, MSG_IMAGE_DIM)) {
        camera_.releaseFrame();
        LOGW(LOG_NORMAL, "Could not copy the image; no reply");
        return;
    }

    const ModelResult r = model_.runOnHeldFrame();   // blocks until core 1 is done
    model_.logResult(r);

    if (!r.ok) {
        LOGW(LOG_NORMAL, "Inference failed; no reply");
        return;
    }

    w.str("res");
    w.array(r.count / 2);
    for (size_t i = 0; i + 1 < r.count; i += 2) {
        w.array(2);
        w.f32(r.values[i]);
        w.f32(r.values[i + 1]);
    }

    if (!w.ok()) {
        LOGW(LOG_NORMAL, "MODEL_INFERENCE did not fit in the send buffer; no reply");
        return;
    }
    send(fd, w.size(), "MODEL_INFERENCE");
}

void MessageHandler::send(int fd, size_t len, const char *what)
{
    const int64_t t0 = esp_timer_get_time();
    const esp_err_t err = wifi_.send(fd, tx_, len);
    const int64_t send_us = esp_timer_get_time() - t0;

    if (err == ESP_OK) {
        LOGI(LOG_LOW, "fd %d: sent %s, %u bytes in %.1f ms", fd, what, (unsigned)len, send_us / 1000.0);
    } else if (err == ESP_ERR_INVALID_STATE) {
        LOGW(LOG_LOW, "fd %d: client disconnected, %s not sent", fd, what);
    } else {
        LOGW(LOG_LOW, "fd %d: sending %s failed: %s", fd, what, esp_err_to_name(err));
    }
}
