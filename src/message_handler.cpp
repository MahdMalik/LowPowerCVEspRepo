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
    if (!msgpack_map_get_uint(msg.payload(), msg.len, "t", &type)) {
        LOGW(LOG_NORMAL, "fd %d: %u-byte message is not a MessagePack map with an integer \"t\"",
                 msg.fd, (unsigned)msg.len);
        wifi_.release(msg);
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
    case MSG_BEGIN_EXPERIMENT:
        handleBeginExperiment(msg.fd, msg);
        break;
    case MSG_INFERENCE_IMAGE:
        handleInferenceImage(msg.fd, msg);
        break;
    case MSG_SAMPLE_INFERENCE:
        LOGI(LOG_LOW, "fd %d: SAMPLE_INFERENCE", msg.fd);
        if (experiment_ != EXP_LATENCY_ENERGY) {
            LOGW(LOG_NORMAL, "SAMPLE_INFERENCE outside a latency/energy experiment; running it anyway");
        }
        if (!runLatencySample(msg.fd, false, nullptr)) {
            LOGE(LOG_HIGH, "SAMPLE_INFERENCE failed; no reply");
        }
        break;
    case MSG_START_FINAL_IDLE:
        runIdleBaseline(msg.fd, MSG_FINAL_IDLE_END, "Final");
        break;
    case MSG_END_EXPERIMENT:
        handleEndExperiment();
        break;
    default:
        LOGW(LOG_NORMAL, "fd %d: unknown message type %" PRIu32, msg.fd, type);
        break;
    }
    wifi_.release(msg);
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
    model_.waitCalibrated();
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
    const float scale = model_.keypointScale(MSG_IMAGE_DIM);
    for (size_t i = 0; i + 1 < r.count; i += 2) {
        w.array(2);
        w.f32(r.values[i] * scale);
        w.f32(r.values[i + 1] * scale);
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

// --------------------------------------------------
// Experiments
// --------------------------------------------------

void MessageHandler::handleBeginExperiment(int fd, const WsMessage &msg)
{
    uint32_t exp = 0;
    if (!msgpack_map_get_uint(msg.payload(), msg.len, "exp", &exp) ||
        (exp != EXP_ACCURACY && exp != EXP_LATENCY_ENERGY)) {
        LOGW(LOG_NORMAL, "BEGIN_EXPERIMENT without a valid \"exp\"; ignored");
        return;
    }
    if (!model_.ready()) {
        LOGE(LOG_HIGH, "BEGIN_EXPERIMENT but the model is not loaded");
    }
    experiment_ = (int)exp;

    if (exp == EXP_ACCURACY) {
        LOGI(LOG_NORMAL, "Accuracy experiment started (images come from the website)");
        return;
    }
    model_.waitCalibrated();
    LOGI(LOG_NORMAL, "Latency/energy experiment started; starting idle baseline "
                     "(simulated inference: %.1f ms)", model_.simulatedInvokeUs() / 1000.0);
    runIdleBaseline(fd, MSG_START_IDLE_END, "Starting");
}

void MessageHandler::handleEndExperiment()
{
    if (experiment_ < 0) {
        LOGI(LOG_LOW, "END_EXPERIMENT with no experiment running");
        return;
    }
    LOGI(LOG_NORMAL, "%s experiment ended",
         experiment_ == EXP_ACCURACY ? "Accuracy" : "Latency/energy");
    experiment_ = -1;
}

// Accuracy: run the model on the website's image (the camera is not used)
// and reply with the keypoints. On any failure the reply has an empty res, so
// the website records a miss and moves on instead of timing out.
void MessageHandler::handleInferenceImage(int fd, const WsMessage &msg)
{
    uint32_t dim = 0;
    const uint8_t *img = nullptr;
    uint32_t img_len = 0;
    ModelResult r;

    if (experiment_ != EXP_ACCURACY) {
        LOGW(LOG_NORMAL, "INFERENCE_IMAGE outside an accuracy experiment; running it anyway");
    }

    if (!msgpack_map_get_uint(msg.payload(), msg.len, "dim", &dim) ||
        !msgpack_map_get_bin(msg.payload(), msg.len, "img", &img, &img_len)) {
        LOGE(LOG_HIGH, "INFERENCE_IMAGE without dim/img");
    } else if (dim == 0 || dim > 1024 || img_len != dim * dim * 3) {
        LOGE(LOG_HIGH, "INFERENCE_IMAGE has dim %" PRIu32 " but %" PRIu32
                       " bytes of image; expected dim*dim*3 = %" PRIu32 " (RGB888)",
             dim, img_len, dim * dim * 3);
    } else if (!model_.ready()) {
        LOGE(LOG_HIGH, "INFERENCE_IMAGE but the model is not loaded");
    } else {
        r = model_.runOnRgb888(img, dim, dim);
        if (!r.ok) {
            LOGE(LOG_HIGH, "Inference on the website image failed");
        } else {
            LOGI(LOG_NORMAL, "Accuracy image %" PRIu32 "x%" PRIu32 "%s | Convert: %.1f ms | "
                             "Model: %.1f ms | Keypoint 0: %.1f %.1f",
                 dim, dim, dim == MODEL_INPUT_W ? "" : " (resized to the model input)",
                 r.preprocess_us / 1000.0, r.invoke_us / 1000.0,
                 r.count > 0 ? r.values[0] * model_.keypointScale(dim) : 0.0f,
                 r.count > 1 ? r.values[1] * model_.keypointScale(dim) : 0.0f);
        }
    }

    MsgPackWriter w(tx_, MSG_TX_BUFFER_BYTES);
    w.map(2);
    w.str("t");   w.uint(MSG_INFERENCE_RESULT);
    w.str("res");
    // Keypoints in pixels of the image that was sent (0..dim). Always exactly
    // one reply; res is empty on any failure.
    const size_t pairs = r.ok ? r.count / 2 : 0;
    const float scale = pairs ? model_.keypointScale(dim) : 1.0f;
    w.array(pairs);
    for (size_t i = 0; i < pairs; i++) {
        w.array(2);
        w.f32(r.values[2 * i] * scale);
        w.f32(r.values[2 * i + 1] * scale);
    }
    send(fd, w.size(), "INFERENCE_RESULT");
}

// One latency/energy data point. idle = true runs everything the same except
// that the inference core sleeps for the calibrated model time instead of
// running the model. The model output is not used either way.
bool MessageHandler::runLatencySample(int fd, bool idle, ModelResult *out)
{
    if (!model_.ready() || !camera_.ready()) {
        LOGE(LOG_HIGH, "Latency sample needs the model and the camera");
        return false;
    }
    model_.waitCalibrated();

    // A dead frame now and then is normal (see cam_hal "incomplete frame").
    bool got = false;
    for (int attempt = 0; attempt < 3 && !got; attempt++) {
        got = camera_.getFrame();
    }
    if (!got) {
        LOGE(LOG_HIGH, "Camera gave no frame");
        return false;
    }

    const ModelResult r = model_.runOnHeldFrame(idle);   // releases the frame
    if (!r.ok) {
        LOGE(LOG_HIGH, "%s failed", idle ? "Simulated inference" : "Inference");
        return false;
    }
    const float fps = camera_.measureFps();
    model_.logResult(r);

    MsgPackWriter w(tx_, MSG_TX_BUFFER_BYTES);
    w.map(15);
    w.str("t");      w.uint(MSG_LATENCY_ENERGY_RESULT);
    w.str("idle");   w.boolean(idle);
    w.str("inf_ms"); w.f32(r.invoke_us / 1000.0f);
    w.str("pwr");    w.f32(r.energy_valid ? r.invoke_avg_power_mw : 0.0f);
    w.str("nrg");    w.f32(r.energy_valid ? (float)r.invoke_energy_mj : 0.0f);
    w.str("pre_ms"); w.f32(r.preprocess_us / 1000.0f);
    w.str("fps");    w.f32(fps);
    w.str("mem_kb"); w.f32(model_.peakModelBytes() / 1024.0f);
    w.str("act_kb"); w.f32(model_.activationBytes() / 1024.0f);
    w.str("pers_kb"); w.f32(model_.persistentBytes() / 1024.0f);
    w.str("arena");  w.str(model_.arenaInSram() ? "sram" : "psram");
    w.str("peak_kb"); w.f32(model_.peakTensorBytes() / 1024.0f);
    w.str("peak_op"); w.uint(model_.peakOp() < 0 ? 0 : (uint32_t)model_.peakOp());
    w.str("peak_op_name"); w.str(model_.peakOpName());
    w.str("peak_tensors");
    w.array(model_.peakTensorCount());
    for (int i = 0; i < model_.peakTensorCount(); i++) {
        const Model::PeakTensor &pt = model_.peakTensor(i);
        w.array(3);
        w.str(pt.name);
        w.uint(pt.bytes);
        w.str(pt.shape);
    }
    if (!r.energy_valid) {
        LOGW(LOG_NORMAL, "No power samples in this window (power monitor off?); pwr/nrg sent as 0");
    }
    send(fd, w.size(), "LATENCY_ENERGY_RESULT");

    if (out != nullptr) {
        *out = r;
    }
    return true;
}

void MessageHandler::runIdleBaseline(int fd, uint32_t endType, const char *name)
{
    const int64_t start = esp_timer_get_time();
    uint32_t runs = 0, with_power = 0, failures = 0;
    double sum_pwr = 0, sum_nrg = 0;

    while (runs < IDLE_BASELINE_SAMPLES) {
        if (wifi_.clientFd() != fd) {
            LOGW(LOG_NORMAL, "%s idle baseline stopped: the website disconnected", name);
            return;
        }
        ModelResult r;
        if (!runLatencySample(fd, true, &r)) {
            if (++failures >= 3) {
                LOGE(LOG_HIGH, "%s idle baseline: 3 failed samples, giving up", name);
                break;
            }
            continue;
        }
        runs++;
        if (r.energy_valid) {
            with_power++;
            sum_pwr += r.invoke_avg_power_mw;
            sum_nrg += r.invoke_energy_mj;
        }
    }

    const float pwr = with_power ? (float)(sum_pwr / with_power) : 0.0f;
    const float nrg = with_power ? (float)(sum_nrg / with_power) : 0.0f;
    LOGI(LOG_NORMAL, "%s idle baseline: %" PRIu32 " simulated inferences in %.1f s | "
                     "mean %.1f mW, %.1f mJ per inference window",
         name, runs, (esp_timer_get_time() - start) / 1e6, pwr, nrg);

    MsgPackWriter w(tx_, MSG_TX_BUFFER_BYTES);
    w.map(3);
    w.str("t");   w.uint(endType);
    w.str("pwr"); w.f32(pwr);
    w.str("nrg"); w.f32(nrg);
    send(fd, w.size(), endType == MSG_START_IDLE_END ? "START_IDLE_END" : "FINAL_IDLE_END");
}
