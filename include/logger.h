#pragma once

#include <stdarg.h>
#include <stdint.h>

#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "esp_err.h"
#include "esp_log.h"

class WifiConnection;

// --------------------------------------------------
// Logging: serial, or the website when it is connected
// --------------------------------------------------
//
// Use the LOGE/LOGW/LOGI macros instead of ESP_LOGx. Each one takes an
// importance first:
//
//   LOGI(LOG_LOW, "sent %u bytes", n);       // serial only, always
//   LOGW(LOG_NORMAL, "camera gave no frame"); // website if connected, else serial
//
// A log at LOG_WEB_MIN_IMPORTANCE or above goes to the website as a
// SERIAL_LOG message while a website is connected; otherwise it prints to
// serial as usual. Logs below that stay on serial. If the website queue is
// full, the log falls back to serial rather than being lost.
//
// Logs printed by ESP-IDF itself (wifi:, cam_hal:, boot) are not routed here
// and always go to serial.

enum LogImportance : uint8_t {
    LOG_LOW    = 0,   // spammy / routine: per-request chatter, periodic power
    LOG_NORMAL = 1,   // results and warnings worth seeing on the website
    LOG_HIGH   = 2,   // errors
};

// Minimum importance sent to the website.
#define LOG_WEB_MIN_IMPORTANCE  LOG_NORMAL
// 1 = logs sent to the website also print to serial (handy while debugging).
#define LOG_WEB_ALSO_SERIAL     0
// Logs waiting to be sent. Beyond this they print to serial instead.
#define LOG_WEB_QUEUE_LEN       32
// Longest log text sent to the website (including "tag: "); longer is cut.
#define LOG_WEB_MAX_CHARS       400

#define LOG_TASK_STACK          4096
#define LOG_TASK_PRIO           3     // below the frame task: replies go first

class Logger {
public:
    // Starts the task that sends queued logs to the website. Before this
    // (and when ENABLE_WIFI is off) everything prints to serial.
    // Call before Model::init(): the queue lives in PSRAM.
    static esp_err_t init(WifiConnection &wifi, int core);

    static void print(LogImportance imp, esp_log_level_t level, const char *tag,
                      const char *fmt, ...) __attribute__((format(printf, 4, 5)));
    static void vprint(LogImportance imp, esp_log_level_t level, const char *tag,
                       const char *fmt, va_list args);

private:
    struct Entry {
        uint8_t level;                    // esp_log_level_t
        char text[LOG_WEB_MAX_CHARS];     // "tag: message"
    };

    static void senderTask(void *arg);
    static void printSerial(esp_log_level_t level, const char *tag, const char *msg);

    static WifiConnection *wifi_;
    static QueueHandle_t queue_;
};

// Shorthands; the file's `static const char *TAG` is the tag.
#define LOGE(imp, fmt, ...) Logger::print((imp), ESP_LOG_ERROR, TAG, fmt, ##__VA_ARGS__)
#define LOGW(imp, fmt, ...) Logger::print((imp), ESP_LOG_WARN,  TAG, fmt, ##__VA_ARGS__)
#define LOGI(imp, fmt, ...) Logger::print((imp), ESP_LOG_INFO,  TAG, fmt, ##__VA_ARGS__)
