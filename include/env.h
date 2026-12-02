#pragma once

// Project-wide switches and task layout.

// Switches for tracking down problems: turn one off at a time and see whether
// the camera errors ("FB-SIZE: incomplete frame") go away.
#define ENABLE_POWER_MONITOR 1   // INA226 init + background sampling
#define ENABLE_INFERENCE     1   // 0 = camera-only: grab frames, no model
// Wi-Fi SoftAP + WebSocket server for the website. The radio adds a lot of
// current draw, so turn this off for clean power measurements.
#define ENABLE_WIFI          1

// Core assignment (ESP32-S3 has two). Core 1 runs only the Model's inference
// worker (Invoke()). Everything else stays on core 0: the frame loop
// (capture + preprocess, then waits on the worker), power sampler, LED task,
// main task and watchdog bookkeeping.
// Also set menuconfig -> Camera configuration -> camera task core to core 0,
// so the camera driver does not compete with inference on core 1.
#define MODEL_TASK_CORE   1
#define HOUSEKEEPING_CORE 0

// Task stack sizes (bytes) and priorities.
// Inference worker (core 1): TFLite Micro needs far more stack than 4 KB.
#define INFERENCE_TASK_STACK 16384
#define INFERENCE_TASK_PRIO  5
// Frame task (core 0): waits for website requests and answers them (camera,
// model, send). Without Wi-Fi it runs camera/model in a loop instead.
#define FRAME_TASK_STACK    8192
#define FRAME_TASK_PRIO     5
#define POWER_TASK_STACK    4096
#define POWER_TASK_PRIO     6     // above inference so 10 ms samples stay on time
#define BLINK_TASK_STACK    3072
#define BLINK_TASK_PRIO     2
