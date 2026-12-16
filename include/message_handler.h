#pragma once

#include <stddef.h>
#include <stdint.h>

#include "esp_err.h"

#include "model.h"

class WifiConnection;
class Camera;
struct WsMessage;

// --------------------------------------------------
// Website protocol
// --------------------------------------------------
//
// Every message is one binary WebSocket frame holding one MessagePack map.
// Keep these in sync with MsgType in the website's lib/socket.js.
//
//   website -> esp   { t: 1 }                     GET_CAMERA_FRAME
//                    { t: 2 }                     GET_MODEL_INFERENCE
//                    { t: 3, exp }                BEGIN_EXPERIMENT  (exp 0 = accuracy,
//                                                 1 = latency/energy: runs the
//                                                 starting idle baseline right away)
//                    { t: 4, dim, img }           INFERENCE_IMAGE   (accuracy; dim 96,
//                                                 128, 160 or 224, resized to the model
//                                                 input if different)
//                    { t: 5 }                     SAMPLE_INFERENCE  (latency/energy)
//                    { t: 6 }                     START_FINAL_IDLE  (latency/energy)
//                    { t: 7 }                     END_EXPERIMENT
//
//   esp -> website   { t: 101, dim, fmt, img }    CAMERA_FRAME
//                    { t: 102, dim, fmt, img,     MODEL_INFERENCE
//                      res: [[x, y] x 21] }
//                    { t: 103, lvl, msg }         SERIAL_LOG
//                    { t: 104, res }              INFERENCE_RESULT  (reply to 4, always
//                                                 exactly one; res in 0..dim pixels of
//                                                 the sent image, empty on failure)
//                    { t: 105, pwr, nrg }         START_IDLE_END
//                    { t: 106, pwr, nrg }         FINAL_IDLE_END
//                    { t: 107, idle, inf_ms, pwr, LATENCY_ENERGY_RESULT (reply to 5,
//                      nrg, pre_ms, fps, mem_kb,    and one per simulated inference
//                      act_kb, pers_kb, arena, peak_kb,  during the idle baselines, idle=true)
//                      peak_op, peak_op_name,
//                      peak_tensors }
//
//   pwr     mean power (mW) of the samples taken while the model ran
//   nrg     energy (mJ) over that window, trapezoidal integration
//   inf_ms  model time (the simulated sleep when idle=true)
//   pre_ms  camera frame -> model input (crop + convert)
//   fps     rate the camera delivers frames, measured right after inference
//   mem_kb  peak RAM of the model during inference (activations + persistent
//           arena + interpreter objects; weights in flash not counted)
//   act_kb  non-persistent arena (planned activations + scratch)
//   pers_kb persistent arena (tensor structs, op data)
//   arena   where the tensor arena lives: "sram" or "psram" (INFERENCE_IN_SRAM)
//   peak_kb tensor-level peak: total size of the intermediate tensors alive
//           at once at the worst op (from tensor lifetimes, no scratch)
//   peak_op index of that op; peak_op_name its builtin name
//   peak_tensors  up to 6 of the tensors alive there, biggest first:
//           [[name, bytes, "[1,48,48,16]"], ...]
//   START/FINAL_IDLE_END pwr, nrg: mean of the idle=true results before it
//
//   dim  side of the square image (the center crop the model sees)
//   fmt  "rgb888": img is dim*dim*3 bytes, R,G,B per pixel, row by row
//   img  MessagePack bin
//   res  model outputs as float32 [x, y] pairs
//   lvl  log level: "E", "W", "I" (also "D", "V")
//   msg  log text, "tag: message" (what serial would show after the timestamp)
enum MsgType : uint32_t {
    MSG_GET_CAMERA_FRAME    = 1,
    MSG_GET_MODEL_INFERENCE = 2,
    MSG_BEGIN_EXPERIMENT    = 3,
    MSG_INFERENCE_IMAGE     = 4,
    MSG_SAMPLE_INFERENCE    = 5,
    MSG_START_FINAL_IDLE    = 6,
    MSG_END_EXPERIMENT      = 7,

    MSG_CAMERA_FRAME        = 101,
    MSG_MODEL_INFERENCE     = 102,
    MSG_SERIAL_LOG          = 103,   // sent by Logger, see logger.h
    MSG_INFERENCE_RESULT    = 104,
    MSG_START_IDLE_END      = 105,
    MSG_FINAL_IDLE_END      = 106,
    MSG_LATENCY_ENERGY_RESULT = 107,
};

static_assert(MODEL_INPUT_W == MODEL_INPUT_H, "the protocol sends square images (one dim)");
#define MSG_IMAGE_DIM    MODEL_INPUT_W
#define MSG_IMAGE_FMT    "rgb888"
#define MSG_IMAGE_BYTES  (MSG_IMAGE_DIM * MSG_IMAGE_DIM * 3)
// Room for the image plus the map, keys and keypoints.
#define MSG_TX_BUFFER_BYTES (MSG_IMAGE_BYTES + 1024)

// BEGIN_EXPERIMENT exp values.
#define EXP_ACCURACY        0
#define EXP_LATENCY_ENERGY  1

// Idle baselines: this many simulated inferences (camera + preprocess +
// sleep on the inference core + result sent), then START/FINAL_IDLE_END.
// Each takes about as long as a real inference (~2.7 s), so 15 is ~40 s:
// the website's wait for START/FINAL_IDLE_END must be longer than that.
#define IDLE_BASELINE_SAMPLES  15

// Waits for requests from the website and answers them. One method per
// request type; add a case to waitAndHandle() and a handleX() for each new
// message.
//
// Runs entirely in the calling task (the frame task on core 0). The Model
// still runs Invoke() on core 1 and this task sleeps until it is done, so the
// camera, model and send buffer are never used by two things at once.
class MessageHandler {
public:
    MessageHandler(WifiConnection &wifi, Camera &camera, Model &model);

    // Allocates the send buffer in PSRAM. Call before Model::init(): the
    // tensor arena takes most of the PSRAM that is left.
    esp_err_t init();
    bool ready() const { return tx_ != nullptr; }

    // Blocks until one request arrives, handles it, returns.
    void waitAndHandle();

private:
    void handleGetCameraFrame(int fd);
    void handleGetModelInference(int fd);
    void handleBeginExperiment(int fd, const WsMessage &msg);
    void handleInferenceImage(int fd, const WsMessage &msg);
    void handleEndExperiment();

    // Capture + preprocess + inference (or the simulated one) + fps, then
    // LATENCY_ENERGY_RESULT. Returns false if nothing was sent.
    bool runLatencySample(int fd, bool idle, ModelResult *out);
    // IDLE_BASELINE_SAMPLES simulated inferences, then endType with the means.
    void runIdleBaseline(int fd, uint32_t endType, const char *name);

    void send(int fd, size_t len, const char *what);

    WifiConnection &wifi_;
    Camera &camera_;
    Model &model_;

    uint8_t *tx_ = nullptr;   // MSG_TX_BUFFER_BYTES, reused for every reply
    int experiment_ = -1;     // EXP_* while an experiment runs, else -1
};
