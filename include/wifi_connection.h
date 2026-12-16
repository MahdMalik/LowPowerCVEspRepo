#pragma once

#include <stdint.h>

#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/event_groups.h"
#include "freertos/semphr.h"
#include "esp_err.h"
#include "esp_event.h"
#include "esp_http_server.h"
#include "esp_netif.h"

// --------------------------------------------------
// Wi-Fi / WebSocket settings
// --------------------------------------------------

// At boot the ESP32 first tries to JOIN existing networks (station mode), in
// order: WIFI_STA_SSID_1, then WIFI_STA_SSID_2. If neither works it HOSTS its
// own network (SoftAP) instead, as before.
//
//  - Joined a network: the router gives the ESP an IP; the boot log prints
//    "Website URL: ws://<ip>:80/ws". Point the website at it with
//    NEXT_PUBLIC_ESP_WS_URL in the website's .env.local (the laptop must be
//    on the same network).
//  - SoftAP: join "LowPowerCV" from the laptop; the website's default
//    ws://192.168.4.1/ws works.
//
// Network names and passwords come from include/wifi_secrets.h. If that file
// does not exist, src/CMakeLists.txt reads them at build time from the
// website's .env.local (WIFI_SSID_1 / WIFI_PASSWORD_1 / WIFI_SSID_2 /
// WIFI_PASSWORD_2) and defines WIFI_FROM_ENV. Both files are gitignored, so
// passwords never get committed. Leave an SSID "" to skip that network.

#if !defined(WIFI_FROM_ENV) && __has_include("wifi_secrets.h")
#include "wifi_secrets.h"
#endif
#ifndef WIFI_STA_SSID_1
#define WIFI_STA_SSID_1     ""
#endif
#ifndef WIFI_STA_PASSWORD_1
#define WIFI_STA_PASSWORD_1 ""
#endif
#ifndef WIFI_STA_SSID_2
#define WIFI_STA_SSID_2     ""
#endif
#ifndef WIFI_STA_PASSWORD_2
#define WIFI_STA_PASSWORD_2 ""
#endif
// How long one join attempt may take (scan + auth + DHCP), and how many
// attempts each network gets before moving on.
// Keep this >= ~8 s: scanning all 13 channels alone takes ~2-3 s, then
// authentication, the WPA handshake and DHCP add a few more.
#define WIFI_STA_TIMEOUT_MS   10000
#define WIFI_STA_ATTEMPTS     2
// Station-mode power save. 0 = radio always on, like SoftAP mode, so power
// measurements and WebSocket latency don't depend on which mode is in use.
// 1 = modem sleep (lower idle power, adds latency to every message).
#define WIFI_STA_POWER_SAVE   0

// SoftAP fallback settings.
#define WIFI_AP_SSID        "LowPowerCV"
#define WIFI_AP_PASSWORD    "lowpowercv"   // 8+ chars for WPA2, or "" for an open network
#define WIFI_AP_CHANNEL     1
#define WIFI_AP_MAX_CLIENTS 2

#define WS_SERVER_PORT      80
#define WS_URI              "/ws"

// Incoming frames up to this size are copied into the queue entry.
#define WS_MAX_RX_BYTES     256
// Bigger messages (INFERENCE_IMAGE: up to a 224x224 RGB888 image, 150,560
// bytes with its msgpack wrapper) are read whole into a PSRAM buffer: a
// preallocated one, or a fresh heap_caps_malloc if that one is still in use.
// A message is never read in part. Messages larger than this close the
// socket (the website never sends one).
#define WS_BIG_RX_BYTES     (224 * 224 * 3 + 1024)
// Incoming messages waiting for the main task. Requests that arrive while it
// is busy (an inference takes seconds) wait here; beyond this they are dropped.
#define WS_RX_QUEUE_LEN     4
// How long one outgoing message may take to send before giving up.
#define WS_SEND_TIMEOUT_S   10
// Only one website connection at a time. When a second one connects:
//   1 = the new one replaces the old one (the old socket is closed)
//   0 = the new one is refused until the current one disconnects
// 1 copes better with Next.js dev mode, which connects, disconnects and
// reconnects on every page load, and with a laptop that vanished without
// closing its socket (that would otherwise hold the slot until keep-alive
// gives up, about 20 s).
#define WS_NEWEST_CLIENT_WINS 0

// One incoming WebSocket frame, as queued for the main task.
struct WsMessage {
    int fd;                          // socket it came from; reply to this
    uint32_t len;
    uint8_t *big;                    // PSRAM buffer holding the message, or nullptr
    bool owned;                      // big was malloc'd for this message (release() frees it)
    uint8_t data[WS_MAX_RX_BYTES];   // small frames live here

    const uint8_t *payload() const { return big != nullptr ? big : data; }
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
    bool connected() const;    // a website is connected
    int clientFd() const;      // the website's socket, or -1

    // Blocks until a message arrives (or `wait` ticks pass). Returns false on timeout.
    bool receive(WsMessage *out, TickType_t wait = portMAX_DELAY);
    // Call when done with a received message: frees the big-frame buffer
    // for the next big message. Harmless for small ones.
    void release(const WsMessage &msg);

    // Sends one binary frame to the client on fd. Blocks until it is all
    // sent. ESP_ERR_INVALID_STATE if fd is not (or no longer) the client.
    // Safe to call from several tasks (replies and logs): one frame goes out
    // at a time, so they never interleave on the socket.
    esp_err_t send(int fd, const uint8_t *data, size_t len);

private:
    static void onWifiEvent(void *arg, esp_event_base_t base, int32_t id, void *data);
    static esp_err_t onWsHandshake(httpd_req_t *req);
    static esp_err_t onWsRequest(httpd_req_t *req);
    static void onSocketClose(httpd_handle_t hd, int sockfd);
    static int sendAll(httpd_handle_t hd, int sockfd, const char *buf, size_t len, int flags);

    esp_err_t startAccessPoint();
    // Tries each configured network in turn. ESP_OK once one gives us an IP.
    esp_err_t startStation();
    bool tryNetwork(const char *ssid, const char *password);
    static void onIpEvent(void *arg, esp_event_base_t base, int32_t id, void *data);

    esp_netif_t *staNetif_ = nullptr;
    EventGroupHandle_t staEvents_ = nullptr;   // STA_GOT_IP / STA_FAILED bits
    StaticEventGroup_t staEventsBuf_;
    volatile bool staJoining_ = false;          // a join attempt is in progress
    volatile bool staUp_ = false;               // joined; reconnect if dropped
    esp_err_t startServer(int core);

    bool isClient(int fd) const;

    httpd_handle_t server_ = nullptr;

    uint8_t *bigBuf_ = nullptr;      // WS_BIG_RX_BYTES in PSRAM
    bool bigBusy_ = false;           // guarded by clientLock_

    // A PSRAM buffer of WS_BIG_RX_BYTES: the preallocated one if free, else
    // a new allocation (*owned = true). nullptr if neither is possible.
    uint8_t *claimBig(bool *owned);
    void releaseBig(uint8_t *buf, bool owned);

    // A message split over several frames (first frame final = false, then
    // CONTINUE frames). Only touched by the httpd task.
    struct Assembly {
        bool active = false;
        bool binary = false;
        int fd = -1;
        uint8_t *buf = nullptr;
        bool owned = false;
        size_t len = 0;
    } asm_;
    void dropAssembly();
    void queueMessage(WsMessage &msg);

    SemaphoreHandle_t sendLock_ = nullptr;
    StaticSemaphore_t sendLockBuf_;

    QueueHandle_t rxQueue_ = nullptr;
    StaticQueue_t rxQueueBuf_;
    uint8_t *rxQueueStorage_ = nullptr;

    // The one WebSocket client's socket, or -1. Written by the httpd task,
    // read by the main task in send().
    mutable portMUX_TYPE clientLock_ = portMUX_INITIALIZER_UNLOCKED;
    int client_ = -1;
};
