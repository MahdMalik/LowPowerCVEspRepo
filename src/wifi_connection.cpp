#include "wifi_connection.h"

#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <sys/socket.h>
#include <unistd.h>

#include "esp_log.h"
#include "logger.h"
#include "esp_mac.h"
#include "esp_heap_caps.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "nvs_flash.h"

static const char *TAG = "wifi";

// --------------------------------------------------
// Setup
// --------------------------------------------------

esp_err_t WifiConnection::init(int core)
{
    if (server_ != nullptr) {
        return ESP_OK;
    }

    // Queue for incoming messages (about 1 KB, internal RAM).
    rxQueueStorage_ = (uint8_t *)malloc(WS_RX_QUEUE_LEN * sizeof(WsMessage));
    if (rxQueueStorage_ == nullptr) {
        return ESP_ERR_NO_MEM;
    }
    rxQueue_ = xQueueCreateStatic(WS_RX_QUEUE_LEN, sizeof(WsMessage), rxQueueStorage_, &rxQueueBuf_);
    sendLock_ = xSemaphoreCreateMutexStatic(&sendLockBuf_);

    bigBuf_ = (uint8_t *)heap_caps_malloc(WS_BIG_RX_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (bigBuf_ == nullptr) {
        LOGW(LOG_NORMAL, "No PSRAM for the %u-byte receive buffer; images from the website will be refused",
             (unsigned)WS_BIG_RX_BYTES);
    }

    // Wi-Fi keeps calibration data in NVS.
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK_WITHOUT_ABORT(nvs_flash_erase());
        err = nvs_flash_init();
    }
    if (err != ESP_OK) {
        LOGE(LOG_HIGH, "NVS init failed: %s", esp_err_to_name(err));
        return err;
    }

    err = esp_netif_init();
    if (err != ESP_OK) {
        LOGE(LOG_HIGH, "esp_netif_init failed: %s", esp_err_to_name(err));
        return err;
    }

    err = esp_event_loop_create_default();
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {   // INVALID_STATE = already exists
        LOGE(LOG_HIGH, "Event loop init failed: %s", esp_err_to_name(err));
        return err;
    }

    staNetif_ = esp_netif_create_default_wifi_sta();
    if (staNetif_ == nullptr) {
        LOGE(LOG_HIGH, "Could not create station netif");
        return ESP_FAIL;
    }

    wifi_init_config_t init_cfg = WIFI_INIT_CONFIG_DEFAULT();
    err = esp_wifi_init(&init_cfg);
    if (err != ESP_OK) {
        LOGE(LOG_HIGH, "esp_wifi_init failed: %s", esp_err_to_name(err));
        return err;
    }
    // Network settings come from wifi_secrets.h every boot, not from NVS.
    esp_wifi_set_storage(WIFI_STORAGE_RAM);

    staEvents_ = xEventGroupCreateStatic(&staEventsBuf_);
    ESP_ERROR_CHECK_WITHOUT_ABORT(esp_event_handler_register(
        WIFI_EVENT, ESP_EVENT_ANY_ID, &WifiConnection::onWifiEvent, this));
    ESP_ERROR_CHECK_WITHOUT_ABORT(esp_event_handler_register(
        IP_EVENT, IP_EVENT_STA_GOT_IP, &WifiConnection::onIpEvent, this));

    err = startStation();
    if (err != ESP_OK) {
        err = startAccessPoint();
        if (err != ESP_OK) {
            return err;
        }
    }

    return startServer(core);
}

// --------------------------------------------------
// Station mode: join an existing network
// --------------------------------------------------

static const EventBits_t STA_GOT_IP = BIT0;
static const EventBits_t STA_FAILED = BIT1;

esp_err_t WifiConnection::startStation()
{
    const char *ssids[] = {WIFI_STA_SSID_1, WIFI_STA_SSID_2};
    const char *passwords[] = {WIFI_STA_PASSWORD_1, WIFI_STA_PASSWORD_2};

    bool any = false;
    for (int i = 0; i < 2; i++) {
        any = any || ssids[i][0] != '\0';
    }
    if (!any) {
        LOGI(LOG_NORMAL, "No networks configured in wifi_secrets.h; starting SoftAP");
        return ESP_ERR_NOT_FOUND;
    }

    esp_err_t err = esp_wifi_set_mode(WIFI_MODE_STA);
    if (err == ESP_OK) err = esp_wifi_start();
    if (err != ESP_OK) {
        LOGE(LOG_HIGH, "Starting station mode failed: %s", esp_err_to_name(err));
        return err;
    }
    esp_wifi_set_ps(WIFI_STA_POWER_SAVE ? WIFI_PS_MIN_MODEM : WIFI_PS_NONE);

    for (int i = 0; i < 2; i++) {
        if (ssids[i][0] == '\0') {
            continue;
        }
        if (tryNetwork(ssids[i], passwords[i])) {
            staUp_ = true;   // from now on, reconnect to this network if it drops
            esp_netif_ip_info_t ip = {};
            esp_netif_get_ip_info(staNetif_, &ip);
            LOGI(LOG_NORMAL, "Joined Wi-Fi \"%s\" as " IPSTR, ssids[i], IP2STR(&ip.ip));
            LOGI(LOG_NORMAL, "Website URL: ws://" IPSTR ":%d%s (set NEXT_PUBLIC_ESP_WS_URL)",
                 IP2STR(&ip.ip), WS_SERVER_PORT, WS_URI);
            return ESP_OK;
        }
    }

    LOGW(LOG_HIGH, "Could not join any configured network; starting SoftAP \"%s\"", WIFI_AP_SSID);
    esp_wifi_stop();
    return ESP_FAIL;
}

bool WifiConnection::tryNetwork(const char *ssid, const char *password)
{
    wifi_config_t cfg = {};
    strncpy((char *)cfg.sta.ssid, ssid, sizeof(cfg.sta.ssid));
    strncpy((char *)cfg.sta.password, password, sizeof(cfg.sta.password));
    // Accept whatever security the network uses, including old WPA(1).
    // (With a password and threshold OPEN the driver silently raises the
    // threshold to WPA2, which would skip a WPA1-only "legacy" network.)
    cfg.sta.threshold.authmode = password[0] != '\0' ? WIFI_AUTH_WPA_PSK : WIFI_AUTH_OPEN;
    cfg.sta.scan_method = WIFI_ALL_CHANNEL_SCAN;
    cfg.sta.sort_method = WIFI_CONNECT_AP_BY_SIGNAL;

    esp_err_t err = esp_wifi_set_config(WIFI_IF_STA, &cfg);
    if (err != ESP_OK) {
        LOGE(LOG_HIGH, "Wi-Fi \"%s\": bad config: %s", ssid, esp_err_to_name(err));
        return false;
    }

    for (int attempt = 1; attempt <= WIFI_STA_ATTEMPTS; attempt++) {
        LOGI(LOG_NORMAL, "Joining Wi-Fi \"%s\" (attempt %d of %d)...", ssid, attempt, WIFI_STA_ATTEMPTS);
        xEventGroupClearBits(staEvents_, STA_GOT_IP | STA_FAILED);
        staJoining_ = true;
        esp_wifi_connect();
        const EventBits_t bits = xEventGroupWaitBits(staEvents_, STA_GOT_IP | STA_FAILED,
                                                     pdTRUE, pdFALSE,
                                                     pdMS_TO_TICKS(WIFI_STA_TIMEOUT_MS));
        staJoining_ = false;
        if (bits & STA_GOT_IP) {
            return true;
        }
        if (!(bits & STA_FAILED)) {
            LOGW(LOG_NORMAL, "Wi-Fi \"%s\": no answer within %d ms", ssid, WIFI_STA_TIMEOUT_MS);
        }
        esp_wifi_disconnect();
        vTaskDelay(pdMS_TO_TICKS(200));
    }
    return false;
}

void WifiConnection::onIpEvent(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    auto *self = static_cast<WifiConnection *>(arg);
    if (id == IP_EVENT_STA_GOT_IP) {
        if (self->staJoining_) {
            xEventGroupSetBits(self->staEvents_, STA_GOT_IP);
        } else {
            auto *e = (ip_event_got_ip_t *)data;
            LOGI(LOG_NORMAL, "Wi-Fi reconnected as " IPSTR, IP2STR(&e->ip_info.ip));
        }
    }
}

// --------------------------------------------------
// SoftAP mode: host our own network (fallback)
// --------------------------------------------------

esp_err_t WifiConnection::startAccessPoint()
{
    esp_netif_t *netif = esp_netif_create_default_wifi_ap();
    if (netif == nullptr) {
        LOGE(LOG_HIGH, "Could not create SoftAP netif");
        return ESP_FAIL;
    }
    esp_err_t err;

    wifi_config_t ap_cfg = {};
    strncpy((char *)ap_cfg.ap.ssid, WIFI_AP_SSID, sizeof(ap_cfg.ap.ssid));
    ap_cfg.ap.ssid_len = strlen(WIFI_AP_SSID);
    strncpy((char *)ap_cfg.ap.password, WIFI_AP_PASSWORD, sizeof(ap_cfg.ap.password));
    ap_cfg.ap.channel = WIFI_AP_CHANNEL;
    ap_cfg.ap.max_connection = WIFI_AP_MAX_CLIENTS;
    ap_cfg.ap.authmode = strlen(WIFI_AP_PASSWORD) == 0 ? WIFI_AUTH_OPEN : WIFI_AUTH_WPA2_PSK;
    ap_cfg.ap.pmf_cfg.required = false;

    if (strlen(WIFI_AP_PASSWORD) != 0 && strlen(WIFI_AP_PASSWORD) < 8) {
        LOGE(LOG_HIGH, "WIFI_AP_PASSWORD must be at least 8 characters (or empty for open)");
        return ESP_ERR_INVALID_ARG;
    }

    err = esp_wifi_set_mode(WIFI_MODE_AP);
    if (err == ESP_OK) err = esp_wifi_set_config(WIFI_IF_AP, &ap_cfg);
    if (err == ESP_OK) err = esp_wifi_start();
    if (err != ESP_OK) {
        LOGE(LOG_HIGH, "Starting SoftAP failed: %s", esp_err_to_name(err));
        return err;
    }

    esp_netif_ip_info_t ip = {};
    esp_netif_get_ip_info(netif, &ip);
    LOGI(LOG_NORMAL, "SoftAP up: SSID \"%s\" (%s), channel %d",
             WIFI_AP_SSID, strlen(WIFI_AP_PASSWORD) ? "WPA2" : "open", WIFI_AP_CHANNEL);
    LOGI(LOG_NORMAL, "Website URL: ws://" IPSTR ":%d%s", IP2STR(&ip.ip), WS_SERVER_PORT, WS_URI);
    return ESP_OK;
}

esp_err_t WifiConnection::startServer(int core)
{
    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
    cfg.server_port = WS_SERVER_PORT;
    cfg.core_id = core;
    cfg.global_user_ctx = this;
    cfg.global_user_ctx_free_fn = [](void *) {};   // we own this object, not httpd
    cfg.close_fn = &WifiConnection::onSocketClose;
    cfg.lru_purge_enable = true;
    // Notice a laptop that left Wi-Fi without closing the socket.
    cfg.keep_alive_enable = true;
    cfg.keep_alive_idle = 5;
    cfg.keep_alive_interval = 5;
    cfg.keep_alive_count = 3;
    cfg.send_wait_timeout = WS_SEND_TIMEOUT_S;

    esp_err_t err = httpd_start(&server_, &cfg);
    if (err != ESP_OK) {
        LOGE(LOG_HIGH, "HTTP server start failed: %s", esp_err_to_name(err));
        server_ = nullptr;
        return err;
    }

    httpd_uri_t ws = {};
    ws.uri = WS_URI;
    ws.method = HTTP_GET;
    ws.handler = &WifiConnection::onWsRequest;
    ws.user_ctx = this;
    ws.is_websocket = true;
    ws.ws_post_handshake_cb = &WifiConnection::onWsHandshake;

    err = httpd_register_uri_handler(server_, &ws);
    if (err != ESP_OK) {
        LOGE(LOG_HIGH, "Registering %s failed: %s", WS_URI, esp_err_to_name(err));
        httpd_stop(server_);
        server_ = nullptr;
        return err;
    }

    LOGI(LOG_NORMAL, "WebSocket server listening on port %d at %s (core %d)",
             WS_SERVER_PORT, WS_URI, core);
    return ESP_OK;
}

// --------------------------------------------------
// Client bookkeeping
// --------------------------------------------------

bool WifiConnection::isClient(int fd) const
{
    taskENTER_CRITICAL(&clientLock_);
    const bool yes = (client_ >= 0 && client_ == fd);
    taskEXIT_CRITICAL(&clientLock_);
    return yes;
}

int WifiConnection::clientFd() const
{
    taskENTER_CRITICAL(&clientLock_);
    const int fd = client_;
    taskEXIT_CRITICAL(&clientLock_);
    return fd;
}

bool WifiConnection::connected() const
{
    taskENTER_CRITICAL(&clientLock_);
    const bool yes = client_ >= 0;
    taskEXIT_CRITICAL(&clientLock_);
    return yes;
}

// --------------------------------------------------
// Callbacks
// --------------------------------------------------

void WifiConnection::onWifiEvent(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    auto *self = static_cast<WifiConnection *>(arg);
    if (id == WIFI_EVENT_STA_DISCONNECTED) {
        auto *e = (wifi_event_sta_disconnected_t *)data;
        if (self->staJoining_) {
            LOGW(LOG_NORMAL, "Wi-Fi \"%.*s\": could not join (reason %d%s)",
                 e->ssid_len, (const char *)e->ssid, e->reason,
                 e->reason == WIFI_REASON_NO_AP_FOUND ? ", network not found" :
                 (e->reason == WIFI_REASON_AUTH_FAIL || e->reason == WIFI_REASON_4WAY_HANDSHAKE_TIMEOUT ||
                  e->reason == WIFI_REASON_HANDSHAKE_TIMEOUT) ? ", wrong password?" : "");
            xEventGroupSetBits(self->staEvents_, STA_FAILED);
        } else if (self->staUp_) {
            LOGW(LOG_HIGH, "Wi-Fi dropped (reason %d), reconnecting", e->reason);
            esp_wifi_connect();
        }
    } else if (id == WIFI_EVENT_AP_STACONNECTED) {
        auto *e = (wifi_event_ap_staconnected_t *)data;
        LOGI(LOG_NORMAL, "Device joined Wi-Fi: " MACSTR " (aid %d)", MAC2STR(e->mac), e->aid);
    } else if (id == WIFI_EVENT_AP_STADISCONNECTED) {
        auto *e = (wifi_event_ap_stadisconnected_t *)data;
        LOGI(LOG_NORMAL, "Device left Wi-Fi: " MACSTR " (aid %d)", MAC2STR(e->mac), e->aid);
    }
}

// Runs once per socket, right after the HTTP -> WebSocket upgrade. (Since
// IDF v6 the handshake no longer goes through the URI handler, so this has to
// be the post-handshake callback.)
esp_err_t WifiConnection::onWsHandshake(httpd_req_t *req)
{
    auto *self = static_cast<WifiConnection *>(req->user_ctx);
    const int fd = httpd_req_to_sockfd(req);

    int previous;
    bool accepted;
    taskENTER_CRITICAL(&self->clientLock_);
    previous = self->client_;
    accepted = previous < 0 || previous == fd || WS_NEWEST_CLIENT_WINS;
    if (accepted) {
        self->client_ = fd;
    }
    taskEXIT_CRITICAL(&self->clientLock_);

    if (!accepted) {
        LOGW(LOG_LOW, "WebSocket client on fd %d refused: fd %d is already connected", fd, previous);
        return ESP_FAIL;   // httpd closes this socket
    }

    // httpd's own send does a single send() call, which can stop early on
    // a big payload (camera images are ~150 KB). Swap in one that loops.
    httpd_sess_set_send_override(req->handle, fd, &WifiConnection::sendAll);

    if (previous >= 0 && previous != fd) {
        LOGI(LOG_NORMAL, "WebSocket client connected (fd %d), replacing fd %d", fd, previous);
        httpd_sess_trigger_close(req->handle, previous);
    } else {
        LOGI(LOG_NORMAL, "WebSocket client connected (fd %d)", fd);
    }
    return ESP_OK;
}

// Called for every incoming frame on an upgraded socket.
esp_err_t WifiConnection::onWsRequest(httpd_req_t *req)
{
    auto *self = static_cast<WifiConnection *>(req->user_ctx);
    const int fd = httpd_req_to_sockfd(req);

    // Only the current client is listened to. A frame from another socket is
    // either the old client being replaced (just close it) or, if nobody is
    // connected, a socket whose handshake callback did not run (adopt it).
    if (!self->isClient(fd)) {
        if (self->connected() || onWsHandshake(req) != ESP_OK) {
            LOGW(LOG_LOW, "fd %d: not the current client, closing", fd);
            return ESP_FAIL;
        }
    }

    // First read only the header to learn this frame's length, then read the
    // whole frame in one go. Never part of one: that would desync the socket.
    httpd_ws_frame_t frame = {};
    esp_err_t err = httpd_ws_recv_frame(req, &frame, 0);
    if (err != ESP_OK) {
        LOGW(LOG_NORMAL, "fd %d: reading frame header failed: %s", fd, esp_err_to_name(err));
        self->dropAssembly();
        return err;
    }

    const bool continuation = frame.type == HTTPD_WS_TYPE_CONTINUE;
    if (continuation && !self->asm_.active) {
        LOGW(LOG_NORMAL, "fd %d: continuation frame with no message started, closing", fd);
        return ESP_FAIL;
    }
    if (!continuation && self->asm_.active) {
        LOGW(LOG_NORMAL, "fd %d: new message before the fragmented one finished; dropping that one", fd);
        self->dropAssembly();
    }

    // ---- Fragmented message: collect frames until the final one.
    if (continuation || !frame.final) {
        Assembly &a = self->asm_;
        if (!continuation) {
            a.buf = self->claimBig(&a.owned);
            if (a.buf == nullptr) {
                LOGE(LOG_HIGH, "fd %d: no memory for a fragmented message, closing", fd);
                return ESP_FAIL;
            }
            a.active = true;
            a.binary = frame.type == HTTPD_WS_TYPE_BINARY;
            a.fd = fd;
            a.len = 0;
        }
        if (a.len + frame.len > WS_BIG_RX_BYTES) {
            LOGW(LOG_NORMAL, "fd %d: fragmented message over %u bytes, closing",
                 fd, (unsigned)WS_BIG_RX_BYTES);
            self->dropAssembly();
            return ESP_FAIL;
        }
        if (frame.len > 0) {
            frame.payload = a.buf + a.len;
            err = httpd_ws_recv_frame(req, &frame, frame.len);
            if (err != ESP_OK) {
                LOGW(LOG_NORMAL, "fd %d: reading frame failed: %s", fd, esp_err_to_name(err));
                self->dropAssembly();
                return err;
            }
            a.len += frame.len;
        }
        if (!frame.final) {
            return ESP_OK;   // more to come
        }

        WsMessage msg;
        msg.fd = fd;
        msg.len = a.len;
        msg.big = a.buf;
        msg.owned = a.owned;
        const bool binary = a.binary;
        a = Assembly();   // ownership moves to msg
        if (!binary) {
            LOGW(LOG_NORMAL, "fd %d: ignoring a fragmented non-binary message (%u bytes)",
                 fd, (unsigned)msg.len);
            self->release(msg);
            return ESP_OK;
        }
        self->queueMessage(msg);
        return ESP_OK;
    }

    // ---- Single-frame message (the usual case).
    if (frame.len > WS_BIG_RX_BYTES) {
        LOGW(LOG_NORMAL, "fd %d: %u-byte frame is too big, closing", fd, (unsigned)frame.len);
        return ESP_FAIL;   // httpd closes the socket
    }

    WsMessage msg;
    msg.fd = fd;
    msg.len = frame.len;
    msg.big = nullptr;
    msg.owned = false;

    if (frame.len > WS_MAX_RX_BYTES) {
        msg.big = self->claimBig(&msg.owned);
        if (msg.big == nullptr) {
            // Can't read it and can't skip it cleanly: close, so the website
            // sees a disconnect instead of waiting for a reply forever.
            LOGE(LOG_HIGH, "fd %d: no memory for a %u-byte message, closing", fd, (unsigned)frame.len);
            return ESP_FAIL;
        }
    }

    if (frame.len > 0) {
        frame.payload = msg.big != nullptr ? msg.big : msg.data;
        err = httpd_ws_recv_frame(req, &frame, frame.len);
        if (err != ESP_OK) {
            LOGW(LOG_NORMAL, "fd %d: reading frame failed: %s", fd, esp_err_to_name(err));
            self->release(msg);
            return err;
        }
    }

    if (frame.type != HTTPD_WS_TYPE_BINARY) {
        LOGW(LOG_NORMAL, "fd %d: ignoring %s frame (%u bytes); the protocol is binary MessagePack",
                 fd, frame.type == HTTPD_WS_TYPE_TEXT ? "text" : "non-binary", (unsigned)frame.len);
        self->release(msg);
        return ESP_OK;
    }

    self->queueMessage(msg);
    return ESP_OK;
}

// Hands a complete message to the main task. Never blocks the httpd task.
void WifiConnection::queueMessage(WsMessage &msg)
{
    if (xQueueSend(rxQueue_, &msg, 0) != pdTRUE) {
        release(msg);
        LOGW(LOG_NORMAL, "fd %d: busy, %u queued requests already; dropping this one",
             msg.fd, (unsigned)WS_RX_QUEUE_LEN);
    }
}

uint8_t *WifiConnection::claimBig(bool *owned)
{
    *owned = false;
    if (bigBuf_ != nullptr) {
        bool claimed = false;
        taskENTER_CRITICAL(&clientLock_);
        if (!bigBusy_) {
            bigBusy_ = true;
            claimed = true;
        }
        taskEXIT_CRITICAL(&clientLock_);
        if (claimed) {
            return bigBuf_;
        }
    }
    // The preallocated buffer is still in use (or missing): the website only
    // sends one image at a time, so this is rare. Try a fresh one.
    uint8_t *buf = (uint8_t *)heap_caps_malloc(WS_BIG_RX_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (buf != nullptr) {
        *owned = true;
    }
    return buf;
}

void WifiConnection::releaseBig(uint8_t *buf, bool owned)
{
    if (buf == nullptr) {
        return;
    }
    if (owned) {
        free(buf);
        return;
    }
    taskENTER_CRITICAL(&clientLock_);
    bigBusy_ = false;
    taskEXIT_CRITICAL(&clientLock_);
}

void WifiConnection::dropAssembly()
{
    if (asm_.active) {
        releaseBig(asm_.buf, asm_.owned);
    }
    asm_ = Assembly();
}

bool WifiConnection::receive(WsMessage *out, TickType_t wait)
{
    if (rxQueue_ == nullptr) {
        vTaskDelay(wait == portMAX_DELAY ? pdMS_TO_TICKS(1000) : wait);
        return false;
    }
    return xQueueReceive(rxQueue_, out, wait) == pdTRUE;
}

void WifiConnection::release(const WsMessage &msg)
{
    releaseBig(msg.big, msg.owned);
}

esp_err_t WifiConnection::send(int fd, const uint8_t *data, size_t len)
{
    if (server_ == nullptr || !isClient(fd)) {
        return ESP_ERR_INVALID_STATE;   // client went away
    }

    httpd_ws_frame_t frame = {};
    frame.final = true;
    frame.type = HTTPD_WS_TYPE_BINARY;
    frame.payload = (uint8_t *)data;
    frame.len = len;

    // The header and payload are separate socket writes; without the lock a
    // log sent from another task could land in the middle of an image.
    xSemaphoreTake(sendLock_, portMAX_DELAY);
    esp_err_t err = httpd_ws_send_frame_async(server_, fd, &frame);
    xSemaphoreGive(sendLock_);
    if (err != ESP_OK) {
        LOGW(LOG_LOW, "fd %d: sending %u bytes failed: %s", fd, (unsigned)len, esp_err_to_name(err));
    }
    return err;
}

// Session send function: keeps calling send() until everything is out. The
// socket's send timeout (send_wait_timeout) stops it if the client stalls.
int WifiConnection::sendAll(httpd_handle_t hd, int sockfd, const char *buf, size_t len, int flags)
{
    (void)hd;
    size_t sent = 0;
    while (sent < len) {
        const int n = ::send(sockfd, buf + sent, len - sent, flags);
        if (n < 0) {
            if (errno == EINTR) continue;
            return (errno == EAGAIN || errno == EWOULDBLOCK) ? HTTPD_SOCK_ERR_TIMEOUT
                                                             : HTTPD_SOCK_ERR_FAIL;
        }
        sent += n;
    }
    return (int)sent;
}

// Called by httpd for every socket it closes (WebSocket or not). It replaces
// the default close, so it must close the socket itself.
void WifiConnection::onSocketClose(httpd_handle_t hd, int sockfd)
{
    auto *self = static_cast<WifiConnection *>(httpd_get_global_user_ctx(hd));
    if (self != nullptr) {
        taskENTER_CRITICAL(&self->clientLock_);
        const bool was_client = self->client_ == sockfd;
        if (was_client) {
            self->client_ = -1;
        }
        taskEXIT_CRITICAL(&self->clientLock_);
        // A fragmented message from this socket will never be finished.
        if (self->asm_.active && self->asm_.fd == sockfd) {
            self->dropAssembly();
        }
        if (was_client) {
            LOGI(LOG_NORMAL, "WebSocket client disconnected (fd %d)", sockfd);
        }
    }
    close(sockfd);
}
