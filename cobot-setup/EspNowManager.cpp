#include "EspNowManager.h"

EspNowManager* EspNowManager::instance = nullptr;

EspNowManager::EspNowManager() {
    instance = this;
    txInFlight = false;
    nextSendEarliestUs = 0;
    hasLastControl = false;
    controlDirty = false;
    lastControlSendUs = 0;
    lastControlMsg = {0.0f, 0.0f, 0.0f};
    
    // 링버퍼 큐 생성
    rxQueue = xQueueCreate(ESP_NOW_QUEUE_LEN, ESP_NOW_MAX_STR_LEN);
    txQueue = xQueueCreate(ESP_NOW_QUEUE_LEN, ESP_NOW_MAX_STR_LEN);
    txControlQueue = xQueueCreate(ESP_NOW_QUEUE_LEN, sizeof(ControlMessage));
}

void EspNowManager::safeQueuePush(QueueHandle_t q, const char* data) {
    if (xQueueSend(q, data, 0) != pdTRUE) {
        char dummy[ESP_NOW_MAX_STR_LEN];
        xQueueReceive(q, dummy, 0); // 큐가 꽉 차면 가장 오래된 데이터 강제 삭제
        xQueueSend(q, data, 0);     // 최신 데이터 삽입
    }
}

void EspNowManager::safeQueuePushFromISR(QueueHandle_t q, const char* data) {
    BaseType_t woken = pdFALSE;
    if (xQueueSendFromISR(q, data, &woken) != pdTRUE) {
        char dummy[ESP_NOW_MAX_STR_LEN];
        xQueueReceiveFromISR(q, dummy, &woken);
        xQueueSendFromISR(q, data, &woken);
    }
}

bool EspNowManager::begin(const uint8_t* peerMac, uint8_t channel) {
    memcpy(peerAddress, peerMac, 6);
    currentChannel = channel;

    WiFi.mode(WIFI_STA);
    esp_wifi_set_country_code("KR", true);
    WiFi.disconnect(true, true);

    esp_wifi_set_ps(WIFI_PS_NONE);
    esp_wifi_set_promiscuous(true);
    esp_wifi_set_channel(currentChannel, WIFI_SECOND_CHAN_NONE);
    esp_wifi_set_promiscuous(false);
    esp_wifi_set_max_tx_power(80); // 20dBm 송신 파워 최대화

    if (esp_now_init() != ESP_OK) return false;

    // [중요 개선] 스트리밍/지연 방지 극강 안정성을 위해 6Mbps 고정 적용 [cite: 138, 164]
    esp_wifi_config_espnow_rate(WIFI_IF_STA, WIFI_PHY_RATE_6M);

    esp_now_register_recv_cb(onRecvStatic);
    esp_now_register_send_cb(onSentStatic);

    esp_now_peer_info_t peerInfo = {};
    memcpy(peerInfo.peer_addr, peerAddress, 6);
    peerInfo.channel = currentChannel;
    peerInfo.encrypt = false;
    peerInfo.ifidx = WIFI_IF_STA;

    if (esp_now_add_peer(&peerInfo) != ESP_OK) return false;
    return true;
}

bool EspNowManager::changePeer(const uint8_t* newMac) {
    esp_now_del_peer(peerAddress); 
    memcpy(peerAddress, newMac, 6); 
    
    esp_now_peer_info_t peerInfo = {};
    memcpy(peerInfo.peer_addr, peerAddress, 6);
    peerInfo.channel = currentChannel;
    peerInfo.encrypt = false;
    peerInfo.ifidx = WIFI_IF_STA;

    if (esp_now_add_peer(&peerInfo) != ESP_OK) return false;
    return true;
}

void EspNowManager::send(const char* msg) {
    safeQueuePush(txQueue, msg);
}

void EspNowManager::sendControl(float vx, float vy, float omega) {
    lastControlMsg = {vx, vy, omega};
    hasLastControl = true;
    controlDirty = true;
    if (xQueueSend(txControlQueue, &lastControlMsg, 0) != pdTRUE) {
        ControlMessage dummy;
        xQueueReceive(txControlQueue, &dummy, 0);
        xQueueSend(txControlQueue, &lastControlMsg, 0);
    }
}

bool EspNowManager::receive(char* outBuffer) {
    return (xQueueReceive(rxQueue, outBuffer, 0) == pdTRUE);
}

void EspNowManager::update() {
    if (txInFlight) return;

    uint32_t nowUs = micros();
    if ((int32_t)(nowUs - nextSendEarliestUs) < 0) return;

    ControlMessage controlMsg = lastControlMsg;
    bool shouldSendControl = false;

    if (xQueueReceive(txControlQueue, &controlMsg, 0) == pdTRUE) {
        lastControlMsg = controlMsg;
        hasLastControl = true;
        controlDirty = true;
    }

    if (controlDirty) {
        shouldSendControl = true;
        controlDirty = false;
    } else if (hasLastControl && (nowUs - lastControlSendUs) >= CONTROL_RESEND_US) {
        controlMsg = lastControlMsg;
        shouldSendControl = true;
    }

    if (shouldSendControl) {
        esp_err_t err = esp_now_send(
            peerAddress,
            (uint8_t*)&controlMsg,
            sizeof(controlMsg)
        );

        if (err == ESP_OK) {
            txInFlight = true;
            lastControlSendUs = nowUs;
        } else if (err == ESP_ERR_ESPNOW_NO_MEM) {
            nextSendEarliestUs = nowUs + 200;
        } else {
            nextSendEarliestUs = nowUs + 1000;
        }
        return;
    }

    char sendBuf[ESP_NOW_MAX_STR_LEN];
    if (xQueuePeek(txQueue, sendBuf, 0) == pdTRUE) {
        int len = strlen(sendBuf);
        esp_err_t err = esp_now_send(peerAddress, (uint8_t*)sendBuf, len + 1);
        
        if (err == ESP_OK) {
            txInFlight = true;  
            xQueueReceive(txQueue, sendBuf, 0);
        } else if (err == ESP_ERR_ESPNOW_NO_MEM) {
            nextSendEarliestUs = nowUs + 200;
        } else {
            nextSendEarliestUs = nowUs + 1000;
            xQueueReceive(txQueue, sendBuf, 0); 
        }
    }
}

void EspNowManager::onRecv(const uint8_t *incomingData, int len) {
    if (len > 0 && len < ESP_NOW_MAX_STR_LEN) {
        char temp[ESP_NOW_MAX_STR_LEN];
        memcpy(temp, incomingData, len);
        temp[len] = '\0';
        safeQueuePushFromISR(rxQueue, temp);
    }
}

void EspNowManager::onSent(esp_now_send_status_t status) {
    txInFlight = false;
    if (status != ESP_NOW_SEND_SUCCESS) {
        Serial.println("[ESP-NOW] 전송 실패");
    }
}

#if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 3, 0)
void EspNowManager::onSentStatic(const wifi_tx_info_t *info, esp_now_send_status_t status) {
#else
void EspNowManager::onSentStatic(const uint8_t *mac_addr, esp_now_send_status_t status) {
#endif
    if (instance) instance->onSent(status);
}

#if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0)
void EspNowManager::onRecvStatic(const esp_now_recv_info_t *info, const uint8_t *incomingData, int len) {
#else
void EspNowManager::onRecvStatic(const uint8_t *mac, const uint8_t *incomingData, int len) {
#endif
    if (instance) instance->onRecv(incomingData, len);
}