#pragma once

#include <stdint.h>

#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "esp_err.h"
#include "esp_event.h"
#include "esp_http_server.h"

// --------------------------------------------------
// Wi-Fi / WebSocket settings
// --------------------------------------------------

// The ESP32 hosts its own network (SoftAP). Join it from the laptop, then the
// website connects to ws://192.168.4.1:WS_SERVER_PORT/WS_URI. The website
// defaults to ws://192.168.4.1/ws (port 80); override it with
// NEXT_PUBLIC_ESP_WS_URL in the website's .env.local if you change these.
#define WIFI_AP_SSID        "LowPowerCV"
#define WIFI_AP_PASSWORD    "lowpowercv"   // 8+ chars for WPA2, or "" for an open network
#define WIFI_AP_CHANNEL     1
#define WIFI_AP_MAX_CLIENTS 2

#define WS_SERVER_PORT      80
#define WS_URI              "/ws"

// Incoming frames larger than this close the socket (website commands are tiny).
#define WS_MAX_RX_BYTES     256
// Incoming messages waiting for the main task. Requests that arrive while it
// is busy (an inference takes seconds) wait here; beyond this they are dropped.
#define WS_RX_QUEUE_LEN     4
// How long one outgoing message may take to send before giving up.
#define WS_SEND_TIMEOUT_S   10
// How many WebSocket clients are tracked at once.
#define WS_MAX_CLIENTS      4

// One incoming WebSocket frame, as queued for the main task.
struct WsMessage {
    int fd;                          // socket it came from; reply to this
    uint16_t len;
    uint8_t data[WS_MAX_RX_BYTES];
};

// Wi-Fi SoftAP + HTTP server with a WebSocket endpoint for the website.
// The httpd task puts each incoming binary frame on a queue; the main task
// blocks in receive() and replies with send(). It logs Wi-Fi joins/leaves and
// WebSocket connects/disconnects. It does not decode messages: that is the
// MessageHandler's job.
//
// The Wi-Fi driver task is pinned to core 0 via sdkconfig
// (CONFIG_ESP_WIFI_TASK_PINNED_TO_CORE_0, CONFIG_LWIP_TCPIP_TASK_AFFINITY_CPU0);
// the HTTP server task is pinned to the core passed to init().
class WifiConnection {
public:
    // Starts NVS, the network stack, the SoftAP and the server. Call once,
    // before Model::init() (Wi-Fi wants its memory before the tensor arena
    // takes most of the PSRAM).
    esp_err_t init(int core);

    bool ready() const { return server_ != nullptr; }
    int clientCount() const;   // connected WebSocket clients

    // Blocks until a message arrives (or `wait` ticks pass). Returns false on timeout.
    bool receive(WsMessage *out, TickType_t wait = portMAX_DELAY);

    // Sends one binary frame to a client. Blocks until it is all sent.
    esp_err_t send(int fd, const uint8_t *data, size_t len);

private:
    static void onWifiEvent(void *arg, esp_event_base_t base, int32_t id, void *data);
    static esp_err_t onWsHandshake(httpd_req_t *req);
    static esp_err_t onWsRequest(httpd_req_t *req);
    static void onSocketClose(httpd_handle_t hd, int sockfd);
    static int sendAll(httpd_handle_t hd, int sockfd, const char *buf, size_t len, int flags);

    esp_err_t startAccessPoint();
    esp_err_t startServer(int core);

    bool addClient(int fd);
    bool removeClient(int fd);
    bool hasClient(int fd) const;

    httpd_handle_t server_ = nullptr;

    QueueHandle_t rxQueue_ = nullptr;
    StaticQueue_t rxQueueBuf_;
    uint8_t *rxQueueStorage_ = nullptr;

    mutable portMUX_TYPE clientsLock_ = portMUX_INITIALIZER_UNLOCKED;
    int clients_[WS_MAX_CLIENTS] = { -1, -1, -1, -1 };
};
