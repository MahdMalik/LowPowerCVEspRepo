#include "model.h"

#include <inttypes.h>
#include <new>

#include "freertos/task.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"

#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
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

#include "camera.h"
#include "power_monitor.h"

static const char *TAG = "model";

Model::Model(Camera &camera, PowerMonitor *power)
    : camera_(camera), power_(power)
{
    // Semaphores and the worker task are created in init(): this object is a
    // global and its constructor runs before the scheduler starts.
}

float Model::readOutput(int i) const
{
    if (output_->type == kTfLiteFloat32) {
        return output_->data.f[i];
    }
    return ((int)output_->data.int8[i] - output_->params.zero_point) * output_->params.scale;
}

bool Model::init(int core, int priority, uint32_t stack_bytes)
{
    if (interp_ != nullptr) {
        return true;
    }
    if (worker_ != nullptr) {
        return false;   // an earlier init() already failed
    }

    start_ = xSemaphoreCreateBinaryStatic(&startBuf_);
    done_ = xSemaphoreCreateBinaryStatic(&doneBuf_);

    BaseType_t ok = xTaskCreatePinnedToCore(workerEntry, "inference", stack_bytes,
                                            this, priority, &worker_, core);
    if (ok != pdPASS) {
        worker_ = nullptr;
        ESP_LOGE(TAG, "Failed to create inference worker task!");
        return false;
    }

    // The worker sets up the interpreter on its own stack (AllocateTensors
    // needs a lot), then gives done_ once.
    xSemaphoreTake(done_, portMAX_DELAY);
    return interp_ != nullptr;
}

bool Model::setupInterpreter()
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

    if (arena == nullptr) {
        ESP_LOGE(TAG, "Could not allocate %u-byte tensor arena in PSRAM", (unsigned)arena_size);
        return false;
    }

    // This version of esp-tflite-micro has no AllOpsResolver, so the ops are
    // registered by hand. Registering an op the model never uses only costs a
    // little flash. If AllocateTensors() fails with "Didn't find op for builtin
    // opcode 'X'", add the matching resolver->AddX() here (and raise
    // MODEL_MAX_OPS if needed). export_for_tflm.py prints the exact list.
    // Allocated once and never freed: the interpreter keeps pointers into it.
    auto *resolver = new (std::nothrow) tflite::MicroMutableOpResolver<MODEL_MAX_OPS>();
    if (resolver == nullptr) {
        ESP_LOGE(TAG, "Could not allocate op resolver");
        heap_caps_free(arena);
        return false;
    }
    resolver->AddConv2D();
    resolver->AddDepthwiseConv2D();
    resolver->AddFullyConnected();
    resolver->AddAdd();
    resolver->AddSub();
    resolver->AddMul();
    resolver->AddPrelu();
    resolver->AddRelu();
    resolver->AddRelu6();
    resolver->AddLogistic();
    resolver->AddHardSwish();
    resolver->AddMaxPool2D();
    resolver->AddAveragePool2D();
    resolver->AddPad();
    resolver->AddReshape();
    resolver->AddConcatenation();
    resolver->AddMean();
    resolver->AddGather();
    resolver->AddDequantize();
    resolver->AddQuantize();
    resolver->AddResizeBilinear();
    resolver->AddSoftmax();
    resolver->AddTranspose();
    resolver->AddSlice();
    resolver->AddStridedSlice();

    auto *interp = new (std::nothrow) tflite::MicroInterpreter(model, *resolver, arena, arena_size);
    if (interp == nullptr) {
        ESP_LOGE(TAG, "Could not allocate interpreter");
        return false;
    }

    if (interp->AllocateTensors() != kTfLiteOk) {
        // The TFLM log lines just above name the op or tensor that failed.
        ESP_LOGE(TAG, "AllocateTensors() failed (arena %u bytes)", (unsigned)arena_size);
        return false;
    }

    ESP_LOGI(TAG, "Tensor arena: %u bytes used of %u",
             (unsigned)interp->arena_used_bytes(), (unsigned)arena_size);

    TfLiteTensor *input = interp->input(0);
    TfLiteTensor *output = interp->output(0);

    const bool dims_ok =
        input->dims->size == 4 &&
        input->dims->data[0] == 1 &&
        input->dims->data[1] == MODEL_INPUT_H &&
        input->dims->data[2] == MODEL_INPUT_W &&
        input->dims->data[3] == MODEL_INPUT_C;

    if (!dims_ok) {
        ESP_LOGE(TAG, "Unexpected input shape (rank %d); expected [1,%d,%d,%d]",
                 input->dims->size, MODEL_INPUT_H, MODEL_INPUT_W, MODEL_INPUT_C);
        return false;
    }

    if (input->type != kTfLiteFloat32 && input->type != kTfLiteInt8) {
        ESP_LOGE(TAG, "Unsupported input type %d (only float32 and int8 handled)",
                 (int)input->type);
        return false;
    }

    if (output->type != kTfLiteFloat32 && output->type != kTfLiteInt8) {
        ESP_LOGE(TAG, "Unsupported output type %d (only float32 and int8 handled)",
                 (int)output->type);
        return false;
    }

    const size_t elem = (output->type == kTfLiteFloat32) ? sizeof(float) : sizeof(int8_t);
    size_t count = output->bytes / elem;
    if (count != MODEL_OUTPUT_COUNT) {
        ESP_LOGW(TAG, "Model has %u outputs, MODEL_OUTPUT_COUNT is %d; keeping the first %u",
                 (unsigned)count, MODEL_OUTPUT_COUNT,
                 (unsigned)(count < MODEL_OUTPUT_COUNT ? count : MODEL_OUTPUT_COUNT));
        if (count > MODEL_OUTPUT_COUNT) {
            count = MODEL_OUTPUT_COUNT;
        }
    }

    ESP_LOGI(TAG, "Input type %d, output type %d, %u outputs",
             (int)input->type, (int)output->type, (unsigned)count);

    input_ = input;
    output_ = output;
    outputCount_ = count;
    interp_ = interp;   // set last: ready() is true only once all checks passed
    return true;
}

void Model::workerEntry(void *arg)
{
    static_cast<Model *>(arg)->workerLoop();
}

// Runs on the inference core. Sleeps on start_, runs one Invoke(), gives
// done_, repeat. Nothing else is scheduled on that core.
void Model::workerLoop()
{
    const bool ok = setupInterpreter();
    xSemaphoreGive(done_);   // wake init()
    if (!ok) {
        vTaskDelete(NULL);
        return;
    }

    while (true) {
        xSemaphoreTake(start_, portMAX_DELAY);

        ModelResult &r = job_;
        const bool measure = power_ != nullptr && power_->running();
        PowerSample before;
        if (measure) before = power_->getData();

        const int64_t t0 = esp_timer_get_time();
        const TfLiteStatus status = interp_->Invoke();
        r.invoke_us = esp_timer_get_time() - t0;

        if (measure) {
            const PowerSample after = power_->getData();
            if (before.valid && after.valid && after.timestamp_us > before.timestamp_us) {
                r.energy_valid = true;
                r.invoke_energy_mj = after.energy_mj - before.energy_mj;
                // Average over the window the energy was actually integrated over.
                r.invoke_avg_power_mw = (float)(r.invoke_energy_mj /
                    ((after.timestamp_us - before.timestamp_us) / 1e6));
            }
        }

        if (status == kTfLiteOk) {
            r.ok = true;
            r.count = outputCount_;
            for (size_t i = 0; i < outputCount_; i++) {
                r.values[i] = readOutput((int)i);
            }
        }

        xSemaphoreGive(done_);
    }
}

ModelResult Model::runInference()
{
    ModelResult r;
    if (interp_ == nullptr) {
        return r;
    }
    r.frame = ++frames_;

    // Capture and preprocess here, on the caller's core, so the inference
    // core only ever runs Invoke().
    if (!camera_.getFrame()) {
        r.cam_us = camera_.lastGrabUs();
        r.cam_failures = camera_.failures();
        r.model_failures = failures_;
        // Do not spin on a dead camera.
        vTaskDelay(pdMS_TO_TICKS(10));
        return r;
    }
    r.cam_us = camera_.lastGrabUs();
    r.captured = true;

    const int64_t t0 = esp_timer_get_time();
    const bool pre_ok = camera_.preprocess(input_);
    r.preprocess_us = esp_timer_get_time() - t0;

    // Give the buffer back right away so the driver can refill it while the
    // (slow) inference runs.
    camera_.releaseFrame();

    if (pre_ok) {
        // Hand the job to the worker and sleep until it is done. The
        // semaphores order the memory accesses, so no extra lock is needed
        // around job_.
        job_ = r;
        xSemaphoreGive(start_);
        xSemaphoreTake(done_, portMAX_DELAY);
        r = job_;
    }

    if (!r.ok) {
        failures_++;
    }
    r.cam_failures = camera_.failures();
    r.model_failures = failures_;
    return r;
}
