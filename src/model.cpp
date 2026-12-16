#include "model.h"
#include "env.h"
#include "sdkconfig.h"

#if INFERENCE_IN_SRAM && !defined(CONFIG_SPIRAM_TRY_ALLOCATE_WIFI_LWIP)
#warning "INFERENCE_IN_SRAM is on but Wi-Fi/LWIP buffers stay in SRAM: enable CONFIG_SPIRAM_TRY_ALLOCATE_WIFI_LWIP in menuconfig"
#endif

#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <new>

#include "freertos/task.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "logger.h"
#include "esp_timer.h"
#include "esp_random.h"
#include "esp_rom_sys.h"
#include <math.h>

#include "tensorflow/lite/micro/flatbuffer_utils.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/recording_micro_interpreter.h"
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
    calEvents_ = xEventGroupCreateStatic(&calEventsBuf_);
    done_ = xSemaphoreCreateBinaryStatic(&doneBuf_);

    BaseType_t ok = xTaskCreatePinnedToCore(workerEntry, "inference", stack_bytes,
                                            this, priority, &worker_, core);
    if (ok != pdPASS) {
        worker_ = nullptr;
        LOGE(LOG_HIGH, "Failed to create inference worker task!");
        return false;
    }

    // The worker sets up the interpreter on its own stack (AllocateTensors
    // needs a lot), then gives done_ once.
    xSemaphoreTake(done_, portMAX_DELAY);
    return interp_ != nullptr;
}

void Model::reserveSram(size_t bytes)
{
    const size_t before = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    // Plain malloc (not aligned_alloc) so it can be shrunk with realloc later;
    // TFLM aligns its buffers inside the arena itself.
    sramReserve_ = (uint8_t *)heap_caps_malloc(bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    sramReserveBytes_ = sramReserve_ != nullptr ? bytes : 0;

    if (sramReserve_ != nullptr) {
        LOGI(LOG_NORMAL, "reserveSram: %u bytes of internal SRAM held for the activations "
                         "(%u bytes of internal RAM left)",
                 (unsigned)bytes, (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    } else {
        LOGW(LOG_NORMAL, "reserveSram: could not reserve %u bytes (largest internal block %u)",
                 (unsigned)bytes, (unsigned)before);
    }
}

bool Model::setupInterpreter()
{
    const tflite::Model *model = tflite::GetModel(g_model);

    if (model->version() != TFLITE_SCHEMA_VERSION) {
        LOGE(LOG_HIGH, "Model schema version %" PRIu32 " != supported %d",
                 (uint32_t)model->version(), TFLITE_SCHEMA_VERSION);
        return false;
    }

    LOGI(LOG_NORMAL, "Model: %u bytes in flash", g_model_len);

    size_t arena_size = TFLM_ARENA_BYTES;

    if (arena_size == 0) {
        const size_t headroom = 512 * 1024;
        const size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM);

        if (largest <= headroom) {
            LOGE(LOG_HIGH, "Not enough free PSRAM for a tensor arena (largest block %u)",
                     (unsigned)largest);
            return false;
        }
        arena_size = (largest - headroom) & ~(size_t)15;
    }

    uint8_t *arena = (uint8_t *)heap_caps_aligned_alloc(
        16, arena_size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);

    if (arena == nullptr) {
        LOGE(LOG_HIGH, "Could not allocate %u-byte tensor arena in PSRAM", (unsigned)arena_size);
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
        LOGE(LOG_HIGH, "Could not allocate op resolver");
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

    // The recording interpreter behaves the same but keeps track of how the
    // arena is split, so we can report activation vs. persistent memory.
    auto *interp = new (std::nothrow) tflite::RecordingMicroInterpreter(model, *resolver, arena, arena_size);
    if (interp == nullptr) {
        LOGE(LOG_HIGH, "Could not allocate interpreter");
        return false;
    }

    if (interp->AllocateTensors() != kTfLiteOk) {
        // The TFLM log lines just above name the op or tensor that failed.
        LOGE(LOG_HIGH, "AllocateTensors() failed (arena %u bytes)", (unsigned)arena_size);
        return false;
    }

    LOGI(LOG_NORMAL, "Tensor arena: %u bytes used of %u",
             (unsigned)interp->arena_used_bytes(), (unsigned)arena_size);

    const auto *arena_alloc = interp->GetMicroAllocator().GetSimpleMemoryAllocator();
    activationBytes_ = arena_alloc->GetNonPersistentUsedBytes();
    persistentBytes_ = arena_alloc->GetPersistentUsedBytes();
    // Peak RAM the model needs while running (weights stay in flash and are
    // not counted): everything it takes from the arena (persistent data +
    // the planner's peak activation region, scratch buffers included) plus
    // the interpreter and op resolver objects on the heap. The arena is
    // planned ahead, so this is exactly the peak reached during Invoke().
    peakModelBytes_ = activationBytes_ + persistentBytes_ + sizeof(*interp) + sizeof(*resolver);
    LOGI(LOG_NORMAL, "Model peak RAM: %u bytes (%.1f KB) = activations %.1f KB + "
                     "persistent %.1f KB + interpreter/resolver %.1f KB (weights in flash not counted)",
             (unsigned)peakModelBytes_, peakModelBytes_ / 1024.0,
             activationBytes_ / 1024.0, persistentBytes_ / 1024.0,
             (sizeof(*interp) + sizeof(*resolver)) / 1024.0);

    // From here on only the plain interpreter interface is needed.
    tflite::MicroInterpreter *active = interp;

#if INFERENCE_IN_SRAM
    // The PSRAM arena above was the planning run. Now that the activation
    // size is known, rebuild the interpreter with a split arena: activations
    // (everything read and written during Invoke) in the internal SRAM block
    // reserved at boot, persistent data (tensor structs, op data) in PSRAM.
    // The planning interpreter is only dropped once the new one has
    // allocated, so any failure keeps the all-PSRAM arena.
    {
        const size_t np_need = (activationBytes_ + 2048 + 15) & ~(size_t)15;
        const size_t p_need = (persistentBytes_ + 16 * 1024 + 15) & ~(size_t)15;
        const char *why = nullptr;
        uint8_t *sram = sramReserve_;
        uint8_t *pers = nullptr;
        tflite::MicroInterpreter *split = nullptr;
        sramReserve_ = nullptr;

        if (sram == nullptr) {
            why = "no SRAM block was reserved at boot (see the reserveSram log line)";
        } else if (np_need > sramReserveBytes_) {
            why = "activations are larger than the reserved block (raise INFERENCE_SRAM_RESERVE)";
        } else {
            // Give back the unused tail of the reservation (shrinks in place).
            uint8_t *shrunk = (uint8_t *)heap_caps_realloc(sram, np_need,
                                                           MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
            if (shrunk != nullptr) {
                sram = shrunk;
            }
            if (heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) < INFERENCE_SRAM_HEADROOM) {
                why = "would leave less than INFERENCE_SRAM_HEADROOM of internal RAM free";
            } else {
                pers = (uint8_t *)heap_caps_aligned_alloc(16, p_need, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
                tflite::MicroAllocator *alloc = pers == nullptr ? nullptr
                    : tflite::MicroAllocator::Create(pers, p_need, sram, np_need);
                split = alloc == nullptr ? nullptr
                    : new (std::nothrow) tflite::MicroInterpreter(model, *resolver, alloc);
                if (split == nullptr || split->AllocateTensors() != kTfLiteOk) {
                    why = "AllocateTensors() on the split arena failed";
                }
            }
        }

        if (why == nullptr) {
            delete interp;
            heap_caps_free(arena);
            active = split;
            arenaInSram_ = true;
            LOGI(LOG_NORMAL, "Activations moved to internal SRAM: %u bytes; persistent arena %u bytes "
                             "in PSRAM; %u bytes of internal RAM left (largest block %u)",
                     (unsigned)np_need, (unsigned)p_need,
                     (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
                     (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
        } else {
            delete split;
            if (pers != nullptr) {
                heap_caps_free(pers);
            }
            if (sram != nullptr) {
                heap_caps_free(sram);
            }
            LOGW(LOG_NORMAL, "Activations stay in PSRAM: need %u bytes, %s "
                             "(reserved %u, internal free %u, headroom %u)",
                     (unsigned)np_need, why, (unsigned)sramReserveBytes_,
                     (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
                     (unsigned)INFERENCE_SRAM_HEADROOM);
        }
    }
#endif

    printPeakMemory(model);

    TfLiteTensor *input = active->input(0);
    TfLiteTensor *output = active->output(0);

    const bool dims_ok =
        input->dims->size == 4 &&
        input->dims->data[0] == 1 &&
        input->dims->data[1] == MODEL_INPUT_H &&
        input->dims->data[2] == MODEL_INPUT_W &&
        input->dims->data[3] == MODEL_INPUT_C;

    if (!dims_ok) {
        LOGE(LOG_HIGH, "Unexpected input shape (rank %d); expected [1,%d,%d,%d]",
                 input->dims->size, MODEL_INPUT_H, MODEL_INPUT_W, MODEL_INPUT_C);
        return false;
    }

    if (input->type != kTfLiteFloat32 && input->type != kTfLiteInt8) {
        LOGE(LOG_HIGH, "Unsupported input type %d (only float32 and int8 handled)",
                 (int)input->type);
        return false;
    }

    if (output->type != kTfLiteFloat32 && output->type != kTfLiteInt8) {
        LOGE(LOG_HIGH, "Unsupported output type %d (only float32 and int8 handled)",
                 (int)output->type);
        return false;
    }

    const size_t elem = (output->type == kTfLiteFloat32) ? sizeof(float) : sizeof(int8_t);
    size_t count = output->bytes / elem;
    if (count != MODEL_OUTPUT_COUNT) {
        LOGW(LOG_NORMAL, "Model has %u outputs, MODEL_OUTPUT_COUNT is %d; keeping the first %u",
                 (unsigned)count, MODEL_OUTPUT_COUNT,
                 (unsigned)(count < MODEL_OUTPUT_COUNT ? count : MODEL_OUTPUT_COUNT));
        if (count > MODEL_OUTPUT_COUNT) {
            count = MODEL_OUTPUT_COUNT;
        }
    }

    // int8 input: images go in as `byte ^ 0x80` (byte - 128), no math per
    // value. That is only exact if the input quantization maps every byte
    // b in 0..255 (pixel value b/255) to exactly b - 128, i.e. scale 1/255
    // and zero point -128. Check all 256 values; refuse to run otherwise.
    if (input->type == kTfLiteInt8) {
        const float s = input->params.scale;
        const int zp = input->params.zero_point;
        int bad = -1;
        for (int b = 0; b < 256 && bad < 0; b++) {
            int q = (int)lrintf((b / 255.0f) / s) + zp;
            if (q < -128) q = -128;
            if (q > 127)  q = 127;
            if (q != b - 128) bad = b;
        }
        if (bad >= 0) {
            LOGE(LOG_HIGH, "int8 input quantization is scale %.9g, zero point %d: pixel byte %d "
                           "would not map to %d. The fast byte -> int8 conversion needs scale "
                           "1/255 (%.9g) and zero point -128, i.e. the model quantized with an "
                           "input range of exactly [0, 1]. Re-quantize the model. Inference disabled.",
                 s, zp, bad, bad - 128, 1.0f / 255.0f);
            return false;
        }
        LOGI(LOG_NORMAL, "int8 input: scale 1/255, zero point -128, pixels convert as byte ^ 0x80");
    }

    LOGI(LOG_NORMAL, "Input type %d, output type %d, %u outputs",
             (int)input->type, (int)output->type, (unsigned)count);

    input_ = input;
    output_ = output;
    outputCount_ = count;
    interp_ = active;   // set last: ready() is true only once all checks passed
    return true;
}

void Model::workerEntry(void *arg)
{
    static_cast<Model *>(arg)->workerLoop();
}

// Busy-free wait on the inference core: ticks for the bulk, then a short spin
// for the part below one tick (FreeRTOS ticks are 10 ms here).
void Model::sleepUs(int64_t us) const
{
    const int64_t end = esp_timer_get_time() + us;
    const int64_t tick_us = 1000000 / configTICK_RATE_HZ;
    int64_t left = us;
    if (left > tick_us) {
        vTaskDelay((TickType_t)(left / tick_us));
    }
    while ((left = end - esp_timer_get_time()) > 0) {
        esp_rom_delay_us(left > 1000 ? 1000 : (uint32_t)left);
    }
}

// Runs Invoke() on random input a few times and keeps the mean time. Called
// once on the worker, after setup.
void Model::calibrateLatency()
{
    const size_t n = input_->bytes / (input_->type == kTfLiteFloat32 ? sizeof(float) : 1);
    LOGI(LOG_NORMAL, "Latency calibration: %d inferences on random input (model requests wait until done)",
         MODEL_LATENCY_CALIBRATION_RUNS);
    int64_t total = 0;
    int runs = 0;

    for (int i = 0; i < MODEL_LATENCY_CALIBRATION_RUNS; i++) {
        if (input_->type == kTfLiteFloat32) {
            for (size_t k = 0; k < n; k++) {
                input_->data.f[k] = (esp_random() & 0xFFFF) / 65535.0f;
            }
        } else {
            esp_fill_random(input_->data.int8, n);
        }
        const int64_t t0 = esp_timer_get_time();
        const TfLiteStatus st = interp_->Invoke();
        const int64_t dt = esp_timer_get_time() - t0;
        if (st == kTfLiteOk) {
            total += dt;
            runs++;
        }
    }

    simInvokeUs_ = runs > 0 ? total / runs : 0;
    LOGI(LOG_NORMAL, "Latency calibration done: %d runs on random input, mean %.1f ms "
                     "(used as the simulated inference time). Model requests are served now.",
         runs, simInvokeUs_ / 1000.0);
}

// Runs on the inference core. Sleeps on start_, runs one Invoke() (or the
// simulated sleep) inside a power window, gives done_, repeat. Nothing else
// is scheduled on that core.
void Model::workerLoop()
{
    const bool ok = setupInterpreter();
    xSemaphoreGive(done_);   // wake init(): the frame task can serve requests now
    if (!ok) {
        vTaskDelete(NULL);
        return;
    }

    // The calibration takes a few full inferences. It runs after init() has
    // returned, so camera requests are answered meanwhile; a model request
    // that arrives now simply waits until it is done (this task takes jobs in
    // order), and a simulated one therefore always sees the measured time.
    calibrateLatency();
    xEventGroupSetBits(calEvents_, 1);

    while (true) {
        xSemaphoreTake(start_, portMAX_DELAY);

        ModelResult &r = job_;
        const bool simulate = simulate_;
        const bool measure = power_ != nullptr && power_->running();

        if (measure) power_->startWindow();
        const int64_t t0 = esp_timer_get_time();
        TfLiteStatus status = kTfLiteOk;
        if (simulate) {
            sleepUs(simInvokeUs_);
        } else {
            status = interp_->Invoke();
        }
        r.invoke_us = esp_timer_get_time() - t0;
        if (measure) {
            const PowerWindow w = power_->stopWindow();
            if (w.valid) {
                r.energy_valid = true;
                r.invoke_energy_mj = w.energy_mj;
                r.invoke_avg_power_mw = w.avg_power_mw;
            }
        }

        r.simulated = simulate;
        if (status == kTfLiteOk) {
            r.ok = true;
            if (!simulate) {
                r.count = outputCount_;
                for (size_t i = 0; i < outputCount_; i++) {
                    r.values[i] = readOutput((int)i);
                }
            }
        }

        xSemaphoreGive(done_);
    }
}

void Model::execute(ModelResult &r, bool simulate)
{
    // Hand the job to the worker and sleep until it is done. The semaphores
    // order the memory accesses, so no extra lock is needed around job_.
    job_ = r;
    simulate_ = simulate;
    xSemaphoreGive(start_);
    xSemaphoreTake(done_, portMAX_DELAY);
    r = job_;
}

bool Model::calibrated() const
{
    return calEvents_ != nullptr && (xEventGroupGetBits(calEvents_) & 1);
}

void Model::waitCalibrated() const
{
    if (interp_ == nullptr || calibrated()) {
        return;
    }
    LOGI(LOG_NORMAL, "Waiting for the latency calibration to finish...");
    xEventGroupWaitBits(calEvents_, 1, pdFALSE, pdTRUE, portMAX_DELAY);
}

ModelResult Model::runInference()
{
    if (interp_ == nullptr) {
        return ModelResult();
    }
    waitCalibrated();

    // Capture here, on the caller's core, so the inference core only ever
    // runs Invoke().
    if (!camera_.getFrame()) {
        ModelResult r;
        r.frame = ++frames_;
        r.cam_us = camera_.lastGrabUs();
        r.cam_failures = camera_.failures();
        r.model_failures = failures_;
        // Do not spin on a dead camera.
        vTaskDelay(pdMS_TO_TICKS(10));
        return r;
    }
    return runOnHeldFrame();
}

ModelResult Model::runOnHeldFrame(bool simulate)
{
    ModelResult r;
    if (interp_ == nullptr || camera_.frame() == nullptr) {
        camera_.releaseFrame();
        return r;
    }
    waitCalibrated();
    r.frame = ++frames_;
    r.cam_us = camera_.lastGrabUs();
    r.captured = true;

    const int64_t t0 = esp_timer_get_time();
    const bool pre_ok = camera_.preprocess(input_);
    r.preprocess_us = esp_timer_get_time() - t0;

    // Give the buffer back right away so the driver can refill it while the
    // (slow) inference runs.
    camera_.releaseFrame();

    if (pre_ok) {
        execute(r, simulate);
    }

    if (!r.ok) {
        failures_++;
    }
    r.cam_failures = camera_.failures();
    r.model_failures = failures_;
    return r;
}

// Writes one normalized (0..1) value into element idx of the input tensor.
static inline void put_input(TfLiteTensor *t, size_t idx, float v)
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

ModelResult Model::runOnRgb888(const uint8_t *rgb, size_t w, size_t h)
{
    ModelResult r;
    if (interp_ == nullptr || rgb == nullptr || w == 0 || h == 0) {
        return r;
    }
    waitCalibrated();
    r.frame = ++frames_;

    const size_t out_h = (size_t)input_->dims->data[1];
    const size_t out_w = (size_t)input_->dims->data[2];
    const float k = 1.0f / 255.0f;   // same [0, 1] range as the camera path

    const int64_t t0 = esp_timer_get_time();
    if (w == out_w && h == out_h && input_->type == kTfLiteInt8) {
        // Checked at setup: byte b -> b - 128 exactly, which is b ^ 0x80.
        const size_t n = w * h * 3;
        int8_t *dst = input_->data.int8;
        size_t i = 0;
        if ((((uintptr_t)rgb | (uintptr_t)dst) & 3) == 0) {
            typedef uint32_t __attribute__((may_alias)) word_t;
            const word_t *s4 = (const word_t *)rgb;
            word_t *d4 = (word_t *)dst;
            for (; i + 4 <= n; i += 4) {
                *d4++ = *s4++ ^ 0x80808080u;   // 4 pixels' channels at once
            }
        }
        for (; i < n; i++) {
            dst[i] = (int8_t)(rgb[i] ^ 0x80);
        }
    } else if (w == out_w && h == out_h) {
        const size_t n = w * h * 3;
        for (size_t i = 0; i < n; i++) {
            put_input(input_, i, rgb[i] * k);
        }
    } else {
        // Bilinear resize with half-pixel centers (what tf.image.resize and
        // OpenCV's INTER_LINEAR do), straight into the input tensor.
        const float sx = (float)w / out_w;
        const float sy = (float)h / out_h;
        size_t idx = 0;
        for (size_t oy = 0; oy < out_h; oy++) {
            float fy = (oy + 0.5f) * sy - 0.5f;
            if (fy < 0) fy = 0;
            size_t y0 = (size_t)fy;
            if (y0 > h - 1) y0 = h - 1;
            const size_t y1 = y0 + 1 < h ? y0 + 1 : h - 1;
            const float wy = fy - y0 > 1 ? 1 : fy - y0;
            const uint8_t *row0 = rgb + y0 * w * 3;
            const uint8_t *row1 = rgb + y1 * w * 3;

            for (size_t ox = 0; ox < out_w; ox++) {
                float fx = (ox + 0.5f) * sx - 0.5f;
                if (fx < 0) fx = 0;
                size_t x0 = (size_t)fx;
                if (x0 > w - 1) x0 = w - 1;
                const size_t x1 = x0 + 1 < w ? x0 + 1 : w - 1;
                const float wx = fx - x0 > 1 ? 1 : fx - x0;

                for (int c = 0; c < 3; c++) {
                    const float top = row0[x0 * 3 + c] + (row0[x1 * 3 + c] - row0[x0 * 3 + c]) * wx;
                    const float bot = row1[x0 * 3 + c] + (row1[x1 * 3 + c] - row1[x0 * 3 + c]) * wx;
                    const float v = top + (bot - top) * wy;   // 0..255
                    if (input_->type == kTfLiteInt8) {
                        int b = (int)(v + 0.5f);
                        if (b > 255) b = 255;
                        input_->data.int8[idx++] = (int8_t)(b ^ 0x80);
                    } else {
                        put_input(input_, idx++, v * k);
                    }
                }
            }
        }
    }
    r.preprocess_us = esp_timer_get_time() - t0;

    execute(r, false);

    if (!r.ok) {
        failures_++;
    }
    r.model_failures = failures_;
    return r;
}

void Model::logResult(const ModelResult &r) const
{
    char energy_str[64] = "";
    if (r.energy_valid) {
        snprintf(energy_str, sizeof(energy_str), " | %s energy: %.1f mJ (avg %.1f mW)",
                 r.simulated ? "Idle" : "Inference", r.invoke_energy_mj, r.invoke_avg_power_mw);
    }

    LOGI(LOG_NORMAL,
             "Frame %" PRIu32 " | Cam: %.1f ms | Pre: %.1f ms | %s: %.1f ms%s | "
             "Model RAM: %.1f KB | Cam fails: %" PRIu32 " | Model fails: %" PRIu32
             " | Out[0..1]: %.2f %.2f",
             r.frame, r.cam_us / 1000.0, r.preprocess_us / 1000.0,
             r.simulated ? "Simulated model" : "Model", r.invoke_us / 1000.0,
             energy_str, peakModelBytes_ / 1024.0, r.cam_failures, r.model_failures,
             r.count > 0 ? r.values[0] : 0.0f, r.count > 1 ? r.values[1] : 0.0f);
}

// --------------------------------------------------
// Peak memory report
// --------------------------------------------------

static size_t tensor_type_bytes(tflite::TensorType t)
{
    switch (t) {
    case tflite::TensorType_BOOL:
    case tflite::TensorType_INT8:
    case tflite::TensorType_UINT8:
        return 1;
    case tflite::TensorType_INT16:
    case tflite::TensorType_UINT16:
    case tflite::TensorType_FLOAT16:
    case tflite::TensorType_BFLOAT16:
        return 2;
    case tflite::TensorType_INT32:
    case tflite::TensorType_UINT32:
    case tflite::TensorType_FLOAT32:
        return 4;
    case tflite::TensorType_INT64:
    case tflite::TensorType_UINT64:
    case tflite::TensorType_FLOAT64:
    case tflite::TensorType_COMPLEX64:
        return 8;
    case tflite::TensorType_COMPLEX128:
        return 16;
    default:
        return 1;   // sub-byte and exotic types: rough
    }
}

static const char *op_name(const tflite::Model *model, const tflite::Operator *op)
{
    const auto *codes = model->operator_codes();
    if (codes == nullptr || op->opcode_index() >= codes->size()) {
        return "?";
    }
    return tflite::EnumNameBuiltinOperator(
        tflite::micro::GetBuiltinCode(codes->Get(op->opcode_index())));
}

// Works out from the model graph which intermediate tensors are alive at each
// op (from the op that writes them to the last op that reads them), finds the
// op where their total size peaks, and lists those tensors, biggest first.
//
// This is the tensor-level view. The activation number printed before it
// comes from the memory planner and can be somewhat larger: it also holds
// scratch buffers and any gaps from how the planner packs tensors.
void Model::printPeakMemory(const tflite::Model *model)
{
    if (model->subgraphs() == nullptr || model->subgraphs()->size() == 0) {
        return;
    }
    const tflite::SubGraph *sg = model->subgraphs()->Get(0);
    const auto *tensors = sg->tensors();
    const auto *ops = sg->operators();
    const auto *buffers = model->buffers();
    if (tensors == nullptr || ops == nullptr || ops->size() == 0) {
        return;
    }

    const int n = (int)tensors->size();
    const int nops = (int)ops->size();

    int *first = (int *)malloc(n * sizeof(int));
    int *last = (int *)malloc(n * sizeof(int));
    size_t *bytes = (size_t *)malloc(n * sizeof(size_t));
    int *live = (int *)malloc(n * sizeof(int));
    if (!first || !last || !bytes || !live) {
        LOGW(LOG_NORMAL, "Not enough memory for the peak memory report");
        free(first); free(last); free(bytes); free(live);
        return;
    }

    // Size of every tensor that lives in the arena. Constants (weights, kept
    // in flash) and variable tensors (persistent) count as 0.
    for (int i = 0; i < n; i++) {
        const tflite::Tensor *t = tensors->Get(i);
        first[i] = INT_MAX;
        last[i] = -1;
        bytes[i] = 0;

        bool is_const = false;
        if (buffers != nullptr && t->buffer() < buffers->size()) {
            const tflite::Buffer *b = buffers->Get(t->buffer());
            is_const = b != nullptr &&
                       ((b->data() != nullptr && b->data()->size() > 0) || b->offset() > 1);
        }
        if (is_const || t->is_variable()) {
            continue;
        }

        size_t elems = 1;
        if (t->shape() != nullptr) {
            for (uint32_t d = 0; d < t->shape()->size(); d++) {
                const int32_t dim = t->shape()->Get(d);
                elems *= (dim > 0 ? (size_t)dim : 1);
            }
        }
        bytes[i] = elems * tensor_type_bytes(t->type());
    }

    // Lifetimes: graph inputs exist from the start, graph outputs to the end,
    // everything else from the op that writes it to the last op that reads it.
    if (sg->inputs() != nullptr) {
        for (uint32_t k = 0; k < sg->inputs()->size(); k++) {
            const int idx = sg->inputs()->Get(k);
            if (idx >= 0 && idx < n) first[idx] = 0;
        }
    }
    if (sg->outputs() != nullptr) {
        for (uint32_t k = 0; k < sg->outputs()->size(); k++) {
            const int idx = sg->outputs()->Get(k);
            if (idx >= 0 && idx < n) last[idx] = nops - 1;
        }
    }
    for (int i = 0; i < nops; i++) {
        const tflite::Operator *op = ops->Get(i);
        const ::flatbuffers::Vector<int32_t> *lists[2] = { op->inputs(), op->outputs() };
        for (const auto *list : lists) {
            if (list == nullptr) continue;
            for (uint32_t k = 0; k < list->size(); k++) {
                const int idx = list->Get(k);
                if (idx < 0 || idx >= n) continue;
                if (i < first[idx]) first[idx] = i;
                if (i > last[idx]) last[idx] = i;
            }
        }
    }

    // Live bytes at each op; remember the peak.
    int peak_op = 0;
    size_t peak_bytes = 0;
    for (int i = 0; i < nops; i++) {
        size_t sum = 0;
        for (int t = 0; t < n; t++) {
            if (bytes[t] && first[t] <= i && i <= last[t]) sum += bytes[t];
        }
#if MODEL_PRINT_MEMORY_TIMELINE
        LOGI(LOG_LOW, "  op %3d %-22s live %8u B", i, op_name(model, ops->Get(i)), (unsigned)sum);
#endif
        if (sum > peak_bytes) {
            peak_bytes = sum;
            peak_op = i;
        }
    }

    // Tensors alive at the peak, biggest first.
    int nlive = 0;
    for (int t = 0; t < n; t++) {
        if (bytes[t] && first[t] <= peak_op && peak_op <= last[t]) live[nlive++] = t;
    }
    for (int a = 1; a < nlive; a++) {   // insertion sort; only a handful of tensors
        const int v = live[a];
        int b = a - 1;
        while (b >= 0 && bytes[live[b]] < bytes[v]) {
            live[b + 1] = live[b];
            b--;
        }
        live[b + 1] = v;
    }

    LOGI(LOG_NORMAL, "Peak tensor memory: %u bytes (%.1f KB) at op %d of %d (%s), %d tensors alive:",
             (unsigned)peak_bytes, peak_bytes / 1024.0, peak_op, nops,
             op_name(model, ops->Get(peak_op)), nlive);

    peakTensorBytes_ = peak_bytes;
    peakOp_ = peak_op;
    numOps_ = nops;
    snprintf(peakOpName_, sizeof(peakOpName_), "%s", op_name(model, ops->Get(peak_op)));
    peakTensorCount_ = 0;

    for (int k = 0; k < nlive; k++) {
        const int idx = live[k];
        const tflite::Tensor *t = tensors->Get(idx);

        char shape[48] = "[";
        size_t pos = 1;
        if (t->shape() != nullptr) {
            for (uint32_t d = 0; d < t->shape()->size() && pos < sizeof(shape) - 12; d++) {
                pos += snprintf(shape + pos, sizeof(shape) - pos, d ? ",%d" : "%d",
                                (int)t->shape()->Get(d));
            }
        }
        snprintf(shape + pos, sizeof(shape) - pos, "]");

        if (peakTensorCount_ < kMaxPeakTensors) {
            PeakTensor &pt = peakTensors_[peakTensorCount_++];
            snprintf(pt.name, sizeof(pt.name), "%s", t->name() ? t->name()->c_str() : "");
            snprintf(pt.shape, sizeof(pt.shape), "%s", shape);
            pt.bytes = (uint32_t)bytes[idx];
        }

        LOGI(LOG_NORMAL, "  %9u B %5.1f%%  %-20s %-8s ops %d-%d  #%d %s",
                 (unsigned)bytes[idx], peak_bytes ? 100.0 * bytes[idx] / peak_bytes : 0.0,
                 shape, tflite::EnumNameTensorType(t->type()), first[idx], last[idx], idx,
                 t->name() ? t->name()->c_str() : "");
    }

    free(first); free(last); free(bytes); free(live);
}
