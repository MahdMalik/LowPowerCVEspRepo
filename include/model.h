#pragma once

#include <stddef.h>
#include <stdint.h>

#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "freertos/event_groups.h"
#include "tensorflow/lite/micro/micro_interpreter.h"

class Camera;
class PowerMonitor;

// --------------------------------------------------
// Model data (defined in baseline_model_data.cpp)
// --------------------------------------------------

// The symbol names come from `export_for_tflm.py --name`; the default is g_model.
// If you embed several models, give each its own name and switch it here.
extern const unsigned char g_model[];
extern const unsigned int g_model_len;

// --------------------------------------------------
// Model settings
// --------------------------------------------------

#define MODEL_INPUT_W   96
#define MODEL_INPUT_H   96
#define MODEL_INPUT_C   3

// 21 hand landmarks x (x, y)
#define MODEL_OUTPUT_COUNT 42

// Units of the model's (x, y) outputs. The MediaPipe hand-landmark model
// (pruned to its X/Y rows in LowPowerCvML) outputs pixel coordinates of its
// own input image: 0..MODEL_INPUT_W. Set to 1 for a model that outputs 0..1.
// Keypoints sent to the website are always converted to pixels of the image
// the website sees (0..dim).
#define MODEL_OUTPUT_NORMALIZED 0

// Tensor arena in PSRAM. 0 = take the largest free PSRAM block minus 512 KB.
// After a successful run the log prints how much was actually used; set this
// to a fixed value (a bit above it) once you know.
#define TFLM_ARENA_BYTES 0

// Ops registered with the resolver; raise if you add more.
#define MODEL_MAX_OPS 32

// At startup the Model prints its peak RAM (activations + persistent arena +
// interpreter objects), then the peak activation op and every tensor
// alive at the peak op. 1 = also print live activation bytes after every op
// (one line per op, so long for big models).
#define MODEL_PRINT_MEMORY_TIMELINE 0

// At startup the Model runs this many inferences on random input and keeps
// the mean Invoke() time. Idle-baseline runs sleep that long on the inference
// core instead of running the model ("simulated inference").
#define MODEL_LATENCY_CALIBRATION_RUNS 5

// Result of one inference (real or simulated).
struct ModelResult {
    bool ok = false;               // false if capture, preprocess or Invoke failed
    bool captured = false;         // false if the camera gave no frame
    bool simulated = false;        // slept instead of Invoke() (idle baseline)
    float values[MODEL_OUTPUT_COUNT] = {};
    size_t count = 0;              // valid entries in values[]

    int64_t cam_us = 0;            // frame grab (includes waiting for a frame)
    int64_t preprocess_us = 0;
    int64_t invoke_us = 0;         // Invoke() time, or the simulated sleep

    // Only filled when a running PowerMonitor was passed to the Model. The
    // power window is open exactly while Invoke() (or the sleep) runs.
    bool energy_valid = false;
    double invoke_energy_mj = 0;   // trapezoidal energy over the window
    float invoke_avg_power_mw = 0; // mean of the power samples in the window

    uint32_t frame = 0;            // runInference() calls so far
    uint32_t cam_failures = 0;
    uint32_t model_failures = 0;
};

// TFLite Micro hand-landmark model.
//
// init() starts a worker task pinned to the inference core; it lives forever
// and runs nothing but Invoke(). runInference() is a blocking call, roughly
// `await` in other languages: on the caller's core it grabs a frame and
// preprocesses it, then wakes the worker (start_), sleeps until the worker
// signals done_, and returns the result. While it sleeps, the caller's core
// is free for other tasks (power sampling, LED, camera driver).
//
// Call runInference() from one task only; it is not meant for several callers.
class Model {
public:
    // power is optional; when given (and running) each result carries the
    // energy used during Invoke().
    explicit Model(Camera &camera, PowerMonitor *power = nullptr);

    // Starts the worker on `core`, which loads the model, allocates the arena
    // and checks tensor shapes/types. Blocks until that is done. stack_bytes
    // is the worker's stack (TFLite Micro needs a lot).
    bool init(int core, int priority, uint32_t stack_bytes);
    // Reserves `bytes` of internal SRAM for the activations (INFERENCE_IN_SRAM).
    // Call first thing in app_main, before Wi-Fi and the camera split up the
    // internal heap. init() uses the block or gives it back.
    void reserveSram(size_t bytes);
    bool ready() const { return interp_ != nullptr; }

    // Capture -> preprocess (caller's core) -> Invoke (inference core).
    // Blocks until finished.
    ModelResult runInference();

    // Same, but uses the frame the Camera already holds (camera.getFrame()
    // was called by the caller). Releases that frame. Lets the caller also
    // copy the image before the model runs.
    //
    // simulate = true: preprocess as usual, but the inference core sleeps
    // for simulatedInvokeUs() instead of running the model (power is still
    // recorded over that window). No outputs.
    ModelResult runOnHeldFrame(bool simulate = false);

    // Runs the model on an RGB888 image (w x h, row-major, R,G,B per pixel)
    // instead of a camera frame. Any size: if it is not the model input
    // size it is resized (bilinear) on the way into the input tensor.
    ModelResult runOnRgb888(const uint8_t *rgb, size_t w, size_t h);

    // Multiply a model output coordinate by this to get pixels of a dim x dim
    // image showing the same view as the model input.
    float keypointScale(size_t dim) const
    {
        return MODEL_OUTPUT_NORMALIZED ? (float)dim : (float)dim / MODEL_INPUT_W;
    }

    // Mean Invoke() time measured at startup on random input.
    int64_t simulatedInvokeUs() const { return simInvokeUs_; }

    // The latency calibration runs on the inference core after init() returns.
    // Everything that uses the model waits for it first (the run* methods do
    // this themselves): calibration writes random data into the same input
    // tensor, so preprocessing a real image meanwhile would be overwritten.
    // Call it before grabbing a camera frame so the frame is fresh.
    bool calibrated() const;
    void waitCalibrated() const;

    // One log line: timings, energy, failures, first outputs, current power.
    void logResult(const ModelResult &r) const;

    // From the arena after AllocateTensors(). Activation = the planned
    // non-persistent region (intermediate tensors at their peak overlap,
    // plus scratch buffers). Persistent = tensor structs, op data, etc.
    size_t activationBytes() const { return activationBytes_; }
    size_t persistentBytes() const { return persistentBytes_; }
    // Peak RAM of the model during inference: activations + persistent arena
    // + interpreter/resolver objects. Weights (in flash) are not included.
    size_t peakModelBytes() const { return peakModelBytes_; }
    // true if the activations ended up in internal SRAM (INFERENCE_IN_SRAM).
    bool arenaInSram() const { return arenaInSram_; }

    // Tensor-level peak from the graph (tensor lifetimes, not the arena
    // planner): the op where the most intermediate tensors are alive at once,
    // their total size, and the biggest of them.
    static constexpr int kMaxPeakTensors = 6;
    struct PeakTensor {
        char name[40];
        char shape[48];
        uint32_t bytes;
    };
    size_t peakTensorBytes() const { return peakTensorBytes_; }
    int peakOp() const { return peakOp_; }
    int numOps() const { return numOps_; }
    const char *peakOpName() const { return peakOpName_; }
    int peakTensorCount() const { return peakTensorCount_; }
    const PeakTensor &peakTensor(int i) const { return peakTensors_[i]; }

private:
    static void workerEntry(void *arg);
    void workerLoop();
    bool setupInterpreter();
    void calibrateLatency();
    void execute(ModelResult &r, bool simulate);   // hand to the worker, wait
    void sleepUs(int64_t us) const;
    void printPeakMemory(const tflite::Model *model);   // also fills the peak* members
    float readOutput(int i) const;

    Camera &camera_;
    PowerMonitor *power_;

    tflite::MicroInterpreter *interp_ = nullptr;
    TfLiteTensor *input_ = nullptr;
    TfLiteTensor *output_ = nullptr;
    size_t outputCount_ = 0;
    size_t activationBytes_ = 0;
    size_t persistentBytes_ = 0;
    size_t peakModelBytes_ = 0;
    bool arenaInSram_ = false;
    uint8_t *sramReserve_ = nullptr;
    size_t sramReserveBytes_ = 0;
    size_t peakTensorBytes_ = 0;
    int peakOp_ = -1;
    int numOps_ = 0;
    char peakOpName_[24] = "";
    int peakTensorCount_ = 0;
    PeakTensor peakTensors_[kMaxPeakTensors] = {};

    uint32_t frames_ = 0;
    uint32_t failures_ = 0;

    // Caller -> worker: "input tensor is ready, run it".
    // Worker -> caller: "done, job_ holds the result" (also used once at init).
    TaskHandle_t worker_ = nullptr;
    SemaphoreHandle_t start_ = nullptr;
    StaticSemaphore_t startBuf_;
    SemaphoreHandle_t done_ = nullptr;
    StaticSemaphore_t doneBuf_;
    EventGroupHandle_t calEvents_ = nullptr;   // bit 0 = calibration done
    StaticEventGroup_t calEventsBuf_;
    ModelResult job_;   // shared with the worker; handed over via the semaphores
    bool simulate_ = false;   // with job_: sleep instead of Invoke()
    int64_t simInvokeUs_ = 0;
};
