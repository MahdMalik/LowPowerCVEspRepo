#include "wifi_connection.h"

#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <sys/socket.h>
#include <unistd.h>

#include "esp_log.h"
#include "esp_mac.h"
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

    // Wi-Fi keeps calibration data in NVS.
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK_WITHOUT_ABORT(nvs_flash_erase());
        err = nvs_flash_init();
    }
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "NVS init failed: %s", esp_err_to_name(err));
        return err;
    }

    err = esp_netif_init();
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_netif_init failed: %s", esp_err_to_name(err));
        return err;
    }

    err = esp_event_loop_create_default();
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {   // INVALID_STATE = already exists
        ESP_LOGE(TAG, "Event loop init failed: %s", esp_err_to_name(err));
        return err;
    }

    err = startAccessPoint();
    if (err != ESP_OK) {
        return err;
    }

    return startServer(core);
}

esp_err_t WifiConnection::startAccessPoint()
{
    esp_netif_t *netif = esp_netif_create_default_wifi_ap();
    if (netif == nullptr) {
        ESP_LOGE(TAG, "Could not create SoftAP netif");
        return ESP_FAIL;
    }

    wifi_init_config_t init_cfg = WIFI_INIT_CONFIG_DEFAULT();
    esp_err_t err = esp_wifi_init(&init_cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_wifi_init failed: %s", esp_err_to_name(err));
        return err;
    }

    ESP_ERROR_CHECK_WITHOUT_ABORT(esp_event_handler_register(
        WIFI_EVENT, ESP_EVENT_ANY_ID, &WifiConnection::onWifiEvent, this));

    wifi_config_t ap_cfg = {};
    strncpy((char *)ap_cfg.ap.ssid, WIFI_AP_SSID, sizeof(ap_cfg.ap.ssid));
    ap_cfg.ap.ssid_len = strlen(WIFI_AP_SSID);
    strncpy((char *)ap_cfg.ap.password, WIFI_AP_PASSWORD, sizeof(ap_cfg.ap.password));
    ap_cfg.ap.channel = WIFI_AP_CHANNEL;
    ap_cfg.ap.max_connection = WIFI_AP_MAX_CLIENTS;
    ap_cfg.ap.authmode = strlen(WIFI_AP_PASSWORD) == 0 ? WIFI_AUTH_OPEN : WIFI_AUTH_WPA2_PSK;
    ap_cfg.ap.pmf_cfg.required = false;

    if (strlen(WIFI_AP_PASSWORD) != 0 && strlen(WIFI_AP_PASSWORD) < 8) {
        ESP_LOGE(TAG, "WIFI_AP_PASSWORD must be at least 8 characters (or empty for open)");
        return ESP_ERR_INVALID_ARG;
    }

    err = esp_wifi_set_mode(WIFI_MODE_AP);
    if (err == ESP_OK) err = esp_wifi_set_config(WIFI_IF_AP, &ap_cfg);
    if (err == ESP_OK) err = esp_wifi_start();
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Starting SoftAP failed: %s", esp_err_to_name(err));
        return err;
    }

    esp_netif_ip_info_t ip = {};
    esp_netif_get_ip_info(netif, &ip);
    ESP_LOGI(TAG, "SoftAP up: SSID \"%s\" (%s), channel %d",
             WIFI_AP_SSID, strlen(WIFI_AP_PASSWORD) ? "WPA2" : "open", WIFI_AP_CHANNEL);
    ESP_LOGI(TAG, "Website URL: ws://" IPSTR ":%d%s", IP2STR(&ip.ip), WS_SERVER_PORT, WS_URI);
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
        ESP_LOGE(TAG, "HTTP server start failed: %s", esp_err_to_name(err));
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
        ESP_LOGE(TAG, "Registering %s failed: %s", WS_URI, esp_err_to_name(err));
        httpd_stop(server_);
        server_ = nullptr;
        return err;
    }

    ESP_LOGI(TAG, "WebSocket server listening on port %d at %s (core %d)",
             WS_SERVER_PORT, WS_URI, core);
    return ESP_OK;
}

// --------------------------------------------------
// Client bookkeeping
// --------------------------------------------------

bool WifiConnection::addClient(int fd)
{
    bool added = false;
    taskENTER_CRITICAL(&clientsLock_);
    for (int &c : clients_) {
        if (c == fd) { added = true; break; }
    }
    if (!added) {
        for (int &c : clients_) {
            if (c < 0) { c = fd; added = true; break; }
        }
    }
    taskEXIT_CRITICAL(&clientsLock_);
    return added;
}

bool WifiConnection::removeClient(int fd)
{
    bool removed = false;
    taskENTER_CRITICAL(&clientsLock_);
    for (int &c : clients_) {
        if (c == fd) { c = -1; removed = true; }
    }
    taskEXIT_CRITICAL(&clientsLock_);
    return removed;
}

bool WifiConnection::hasClient(int fd) const
{
    bool found = false;
    taskENTER_CRITICAL(&clientsLock_);
    for (int c : clients_) {
        if (c == fd) found = true;
    }
    taskEXIT_CRITICAL(&clientsLock_);
    return found;
}

int WifiConnection::clientCount() const
{
    int n = 0;
    taskENTER_CRITICAL(&clientsLock_);
    for (int c : clients_) {
        if (c >= 0) n++;
    }
    taskEXIT_CRITICAL(&clientsLock_);
    return n;
}

// --------------------------------------------------
// Callbacks
// --------------------------------------------------

void WifiConnection::onWifiEvent(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (id == WIFI_EVENT_AP_STACONNECTED) {
        auto *e = (wifi_event_ap_staconnected_t *)data;
        ESP_LOGI(TAG, "Device joined Wi-Fi: " MACSTR " (aid %d)", MAC2STR(e->mac), e->aid);
    } else if (id == WIFI_EVENT_AP_STADISCONNECTED) {
        auto *e = (wifi_event_ap_stadisconnected_t *)data;
        ESP_LOGI(TAG, "Device left Wi-Fi: " MACSTR " (aid %d)", MAC2STR(e->mac), e->aid);
    }
}

// Runs once per socket, right after the HTTP -> WebSocket upgrade. (Since
// IDF v6 the handshake no longer goes through the URI handler, so this has to
// be the post-handshake callback.)
esp_err_t WifiConnection::onWsHandshake(httpd_req_t *req)
{
    auto *self = static_cast<WifiConnection *>(req->user_ctx);
    const int fd = httpd_req_to_sockfd(req);

    // httpd's own send does a single send() call, which can stop early on
    // a big payload (camera images are ~150 KB). Swap in one that loops.
    httpd_sess_set_send_override(req->handle, fd, &WifiConnection::sendAll);

    if (self->addClient(fd)) {
        ESP_LOGI(TAG, "WebSocket client connected (fd %d, %d total)", fd, self->clientCount());
    } else {
        ESP_LOGW(TAG, "WebSocket client connected (fd %d) but the client table is full", fd);
    }
    return ESP_OK;
}

// Called for every incoming frame on an upgraded socket.
esp_err_t WifiConnection::onWsRequest(httpd_req_t *req)
{
    auto *self = static_cast<WifiConnection *>(req->user_ctx);
    const int fd = httpd_req_to_sockfd(req);

    // Safety net in case the handshake callback did not run for this socket.
    if (!self->hasClient(fd)) {
        onWsHandshake(req);
    }

    // First read only the header to learn the length.
    httpd_ws_frame_t frame = {};
    esp_err_t err = httpd_ws_recv_frame(req, &frame, 0);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "fd %d: reading frame header failed: %s", fd, esp_err_to_name(err));
        return err;
    }

    if (frame.len > WS_MAX_RX_BYTES) {
        ESP_LOGW(TAG, "fd %d: %u-byte frame is over WS_MAX_RX_BYTES, closing",
                 fd, (unsigned)frame.len);
        return ESP_FAIL;   // httpd closes the socket
    }

    uint8_t *buf = nullptr;
    if (frame.len > 0) {
        buf = (uint8_t *)malloc(frame.len);
        if (buf == nullptr) {
            return ESP_ERR_NO_MEM;
        }
        frame.payload = buf;
        err = httpd_ws_recv_frame(req, &frame, frame.len);
        if (err != ESP_OK) {
            ESP_LOGW(TAG, "fd %d: reading frame failed: %s", fd, esp_err_to_name(err));
            free(buf);
            return err;
        }
    }

    if (frame.type != HTTPD_WS_TYPE_BINARY) {
        ESP_LOGW(TAG, "fd %d: ignoring %s frame (%u bytes); the protocol is binary MessagePack",
                 fd, frame.type == HTTPD_WS_TYPE_TEXT ? "text" : "non-binary", (unsigned)frame.len);
        free(buf);
        return ESP_OK;
    }

    // Hand it to the main task. Never block the httpd task here.
    WsMessage msg;
    msg.fd = fd;
    msg.len = (uint16_t)frame.len;
    if (frame.len) {
        memcpy(msg.data, buf, frame.len);
    }
    free(buf);

    if (xQueueSend(self->rxQueue_, &msg, 0) != pdTRUE) {
        ESP_LOGW(TAG, "fd %d: busy, %u queued requests already; dropping this one",
                 fd, (unsigned)WS_RX_QUEUE_LEN);
    }
    return ESP_OK;
}

bool WifiConnection::receive(WsMessage *out, TickType_t wait)
{
    if (rxQueue_ == nullptr) {
        vTaskDelay(wait == portMAX_DELAY ? pdMS_TO_TICKS(1000) : wait);
        return false;
    }
    return xQueueReceive(rxQueue_, out, wait) == pdTRUE;
}

esp_err_t WifiConnection::send(int fd, const uint8_t *data, size_t len)
{
    if (server_ == nullptr || !hasClient(fd)) {
        return ESP_ERR_INVALID_STATE;   // client went away
    }

    httpd_ws_frame_t frame = {};
    frame.final = true;
    frame.type = HTTPD_WS_TYPE_BINARY;
    frame.payload = (uint8_t *)data;
    frame.len = len;

    esp_err_t err = httpd_ws_send_frame_async(server_, fd, &frame);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "fd %d: sending %u bytes failed: %s", fd, (unsigned)len, esp_err_to_name(err));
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
    if (self != nullptr && self->removeClient(sockfd)) {
        ESP_LOGI(TAG, "WebSocket client disconnected (fd %d, %d left)", sockfd, self->clientCount());
    }
    close(sockfd);
}
