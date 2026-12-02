#pragma once

#include <stddef.h>
#include <stdint.h>

#include "esp_err.h"

#include "model.h"

class WifiConnection;
class Camera;

// --------------------------------------------------
// Website protocol
// --------------------------------------------------
//
// Every message is one binary WebSocket frame holding one MessagePack map.
// Keep these in sync with MsgType in the website's lib/socket.js.
//
//   website -> esp   { t: 1 }                     GET_CAMERA_FRAME
//                    { t: 2 }                     GET_MODEL_INFERENCE
//
//   esp -> website   { t: 101, dim, fmt, img }    CAMERA_FRAME
//                    { t: 102, dim, fmt, img,     MODEL_INFERENCE
//                      res: [[x, y] x 21] }
//                    { t: 103, lvl, msg }         SERIAL_LOG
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

    MSG_CAMERA_FRAME        = 101,
    MSG_MODEL_INFERENCE     = 102,
    MSG_SERIAL_LOG          = 103,   // sent by Logger, see logger.h
};

static_assert(MODEL_INPUT_W == MODEL_INPUT_H, "the protocol sends square images (one dim)");
#define MSG_IMAGE_DIM    MODEL_INPUT_W
#define MSG_IMAGE_FMT    "rgb888"
#define MSG_IMAGE_BYTES  (MSG_IMAGE_DIM * MSG_IMAGE_DIM * 3)
// Room for the image plus the map, keys and keypoints.
#define MSG_TX_BUFFER_BYTES (MSG_IMAGE_BYTES + 1024)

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

    void send(int fd, size_t len, const char *what);

    WifiConnection &wifi_;
    Camera &camera_;
    Model &model_;

    uint8_t *tx_ = nullptr;   // MSG_TX_BUFFER_BYTES, reused for every reply
};
