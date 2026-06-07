#pragma once
#include <Arduino.h>
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <esp_arduino_version.h>

#define ESP_NOW_MAX_STR_LEN 250
#define ESP_NOW_QUEUE_LEN   30

typedef struct {
    float vx;
    float vy;
    float omega;
} ControlMessage;

class EspNowManager {
public:
    EspNowManager();
    
    // 초기화 및 피어 설정
    bool begin(const uint8_t* peerMac, uint8_t channel = 13);
    
    // 런타임 중 타겟 MAC 주소 변경
    bool changePeer(const uint8_t* newMac);

    // 데이터 송수신 (Queue 기반)
    void send(const char* msg);
    void sendControl(float vx, float vy, float omega);
    bool receive(char* outBuffer);

    // 메인 루프에서 지속적으로 호출해야 하는 송신 처리기
    void update();

private:
    static EspNowManager* instance;
    
    uint8_t peerAddress[6];
    uint8_t currentChannel;

    // 송수신 링버퍼(Queue)
    QueueHandle_t rxQueue;
    QueueHandle_t txQueue;
    QueueHandle_t txControlQueue;

    // 송신 상태 관리
    volatile bool txInFlight;
    uint32_t nextSendEarliestUs;
    ControlMessage lastControlMsg;
    bool hasLastControl;
    bool controlDirty;
    uint32_t lastControlSendUs;
    static const uint32_t CONTROL_RESEND_US = 50000;

    // 링버퍼 유틸리티 (오래된 데이터 덮어쓰기)
    void safeQueuePush(QueueHandle_t q, const char* data);
    void safeQueuePushFromISR(QueueHandle_t q, const char* data);

    // 내부 이벤트 핸들러
    void onRecv(const uint8_t *incomingData, int len);
    void onSent(esp_now_send_status_t status);

    // 정적(Static) 콜백 함수 (ESP-NOW API 호환용)
#if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 3, 0)
    static void onSentStatic(const wifi_tx_info_t *info, esp_now_send_status_t status);
#else
    static void onSentStatic(const uint8_t *mac_addr, esp_now_send_status_t status);
#endif

#if ESP_ARDUINO_VERSION >= ESP_ARDUINO_VERSION_VAL(3, 0, 0)
    static void onRecvStatic(const esp_now_recv_info_t *info, const uint8_t *incomingData, int len);
#else
    static void onRecvStatic(const uint8_t *mac, const uint8_t *incomingData, int len);
#endif
};