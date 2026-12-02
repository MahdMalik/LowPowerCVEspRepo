#include "logger.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "freertos/task.h"
#include "esp_heap_caps.h"

#include "message_handler.h"
#include "msgpack_lite.h"
#include "wifi_connection.h"

static const char *TAG = "log";

WifiConnection *Logger::wifi_ = nullptr;
QueueHandle_t Logger::queue_ = nullptr;

// Serial lines up to this long are formatted on the stack; longer ones on the heap.
#define LOG_SERIAL_STACK_CHARS 256

static const char *level_letter(esp_log_level_t level)
{
    switch (level) {
    case ESP_LOG_ERROR:   return "E";
    case ESP_LOG_WARN:    return "W";
    case ESP_LOG_DEBUG:   return "D";
    case ESP_LOG_VERBOSE: return "V";
    default:              return "I";
    }
}

esp_err_t Logger::init(WifiConnection &wifi, int core)
{
    if (queue_ != nullptr) {
        return ESP_OK;
    }

    static StaticQueue_t queue_buf;
    uint8_t *storage = (uint8_t *)heap_caps_malloc(LOG_WEB_QUEUE_LEN * sizeof(Entry), MALLOC_CAP_SPIRAM);
    if (storage == nullptr) {
        ESP_LOGE(TAG, "Could not allocate the log queue");
        return ESP_ERR_NO_MEM;
    }
    QueueHandle_t q = xQueueCreateStatic(LOG_WEB_QUEUE_LEN, sizeof(Entry), storage, &queue_buf);

    wifi_ = &wifi;
    // The task gets the queue as its argument: it can start running before
    // queue_ is set below (queue_ is only what tells print() to use it).
    if (xTaskCreatePinnedToCore(senderTask, "log_tx", LOG_TASK_STACK, q,
                                LOG_TASK_PRIO, nullptr, core) != pdPASS) {
        ESP_LOGE(TAG, "Failed to create log sender task");
        wifi_ = nullptr;
        return ESP_ERR_NO_MEM;
    }
    queue_ = q;   // set last: print() starts queueing from here on
    return ESP_OK;
}

void Logger::print(LogImportance imp, esp_log_level_t level, const char *tag, const char *fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    vprint(imp, level, tag, fmt, args);
    va_end(args);
}

void Logger::vprint(LogImportance imp, esp_log_level_t level, const char *tag,
                    const char *fmt, va_list args)
{
    if (imp >= LOG_WEB_MIN_IMPORTANCE && queue_ != nullptr && wifi_->connected()) {
        Entry e;
        e.level = (uint8_t)level;
        int n = snprintf(e.text, sizeof(e.text), "%s: ", tag);
        if (n < 0 || n >= (int)sizeof(e.text)) {
            n = 0;
        }
        va_list copy;
        va_copy(copy, args);
        vsnprintf(e.text + n, sizeof(e.text) - n, fmt, copy);
        va_end(copy);

        if (xQueueSend(queue_, &e, 0) == pdTRUE && !LOG_WEB_ALSO_SERIAL) {
            return;
        }
        // Queue full (or echo on): print to serial below as well.
    }

    // Serial: format the whole line, on the heap if it is long (the peak
    // memory report has long tensor names).
    char stack_buf[LOG_SERIAL_STACK_CHARS];
    va_list copy;
    va_copy(copy, args);
    const int len = vsnprintf(stack_buf, sizeof(stack_buf), fmt, copy);
    va_end(copy);

    if (len >= (int)sizeof(stack_buf)) {
        char *big = (char *)malloc(len + 1);
        if (big != nullptr) {
            va_copy(copy, args);
            vsnprintf(big, len + 1, fmt, copy);
            va_end(copy);
            printSerial(level, tag, big);
            free(big);
            return;
        }
    }
    printSerial(level, tag, stack_buf);
}

void Logger::printSerial(esp_log_level_t level, const char *tag, const char *msg)
{
    ESP_LOG_LEVEL(level, tag, "%s", msg);
}

// Sends queued logs as SERIAL_LOG messages: { t: 103, lvl: "I", msg: "tag: text" }.
// It is the only place logs are sent from, so the model task on core 1 and the
// httpd task never wait on the network: they just queue.
void Logger::senderTask(void *arg)
{
    QueueHandle_t queue = static_cast<QueueHandle_t>(arg);
    static Entry e;
    static uint8_t buf[LOG_WEB_MAX_CHARS + 32];

    while (true) {
        if (xQueueReceive(queue, &e, portMAX_DELAY) != pdTRUE) {
            continue;
        }

        MsgPackWriter w(buf, sizeof(buf));
        w.map(3);
        w.str("t");   w.uint(MSG_SERIAL_LOG);
        w.str("lvl"); w.str(level_letter((esp_log_level_t)e.level));
        w.str("msg"); w.str(e.text);

        const int fd = wifi_->clientFd();
        if (!w.ok() || fd < 0 || wifi_->send(fd, buf, w.size()) != ESP_OK) {
            // The website went away (or the log did not fit): keep it on serial.
            // Not through print(), which could queue it again.
            const char *colon = strchr(e.text, ':');
            if (colon != nullptr && colon[1] == ' ') {
                char tag[24];
                const size_t tag_len = (size_t)(colon - e.text) < sizeof(tag) - 1
                                       ? (size_t)(colon - e.text) : sizeof(tag) - 1;
                memcpy(tag, e.text, tag_len);
                tag[tag_len] = '\0';
                printSerial((esp_log_level_t)e.level, tag, colon + 2);
            } else {
                printSerial((esp_log_level_t)e.level, TAG, e.text);
            }
        }
    }
}
