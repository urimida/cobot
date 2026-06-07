#include <Arduino.h>
#include <WiFi.h>
#include <esp_wifi.h>
#include <driver/i2s.h>
#include "EspNowManager.h"

// =====================================================
// 마이크 ESP32 통합 송신부
// - INMP441 I2S 마이크 → PC 오디오 스트리밍 (Whisper STT)
// - PC 음성 명령 (CMD:...) → vx,vy,omega 변환 → ESP-NOW
// - PC 비전 명령 (vx,vy,omega) → ESP-NOW 그대로 전달
// - 타겟: 모바일 로봇 ESP32 30:76:F5:AA:2C:A4
// =====================================================

// -----------------------------
// INMP441 I2S 핀 설정
// -----------------------------
#define I2S_WS   25
#define I2S_SCK  26
#define I2S_SD   33

#define SAMPLE_RATE 16000
#define CHUNK_SIZE  512

// -----------------------------
// LED / BOOT 버튼
// -----------------------------
#define LED_PIN 2
#define BOOT_BUTTON_PIN 0

bool lastBootButtonState = HIGH;

// Python 코드와 맞추는 동기 헤더
const uint8_t SYNC_WORD[4] = {0xAA, 0x55, 0xAA, 0x55};

// -----------------------------
// ESP-NOW 설정
// -----------------------------
EspNowManager espNow;
static const int ESPNOW_CHANNEL = 1;

// 모바일 로봇 ESP32 MAC
uint8_t targetMacAddress[] = {0x30, 0x76, 0xF5, 0xAA, 0x2C, 0xA4};

// 음성 명령 기본 속도
static const float VOICE_LINEAR_SPEED = 0.5f;
static const float VOICE_OMEGA_SPEED = 0.3f;

// -----------------------------
// 오디오 전송 상태
// -----------------------------
bool audioStreamingEnabled = true;

// -----------------------------
// 오디오 큐
// -----------------------------
QueueHandle_t audioQueue;

int32_t i2sRawBuffer[CHUNK_SIZE];
int16_t audioBuffer[CHUNK_SIZE];

// -----------------------------
// 명령 수신 관련
// -----------------------------
String commandBuffer = "";

unsigned long ledOffAt = 0;
bool ledIsOn = false;

// =====================================================
// MAC 관련 함수
// =====================================================
String macToString(const uint8_t *mac) {
  char buf[18];
  snprintf(
    buf,
    sizeof(buf),
    "%02X:%02X:%02X:%02X:%02X:%02X",
    mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]
  );
  return String(buf);
}

bool isZeroMac(const uint8_t *mac) {
  for (int i = 0; i < 6; i++) {
    if (mac[i] != 0x00) return false;
  }
  return true;
}

bool getStaMac(uint8_t *mac) {
  WiFi.mode(WIFI_STA);
  delay(200);

  esp_err_t result = esp_wifi_get_mac(WIFI_IF_STA, mac);

  if (result == ESP_OK && !isZeroMac(mac)) {
    return true;
  }

  String wifiMac = WiFi.macAddress();

  int values[6];
  int parsed = sscanf(
    wifiMac.c_str(),
    "%x:%x:%x:%x:%x:%x",
    &values[0], &values[1], &values[2],
    &values[3], &values[4], &values[5]
  );

  if (parsed == 6) {
    for (int i = 0; i < 6; i++) {
      mac[i] = (uint8_t)values[i];
    }

    if (!isZeroMac(mac)) {
      return true;
    }
  }

  uint64_t chipid = ESP.getEfuseMac();

  mac[0] = (uint8_t)(chipid >> 40);
  mac[1] = (uint8_t)(chipid >> 32);
  mac[2] = (uint8_t)(chipid >> 24);
  mac[3] = (uint8_t)(chipid >> 16);
  mac[4] = (uint8_t)(chipid >> 8);
  mac[5] = (uint8_t)(chipid);

  return !isZeroMac(mac);
}

void printStatus() {
  uint8_t myMac[6] = {0};
  bool macOk = getStaMac(myMac);

  Serial.println();
  Serial.println("========== MIC ESP32 STATUS ==========");

  if (macOk) {
    Serial.print("내 MAC 주소: ");
    Serial.println(macToString(myMac));
  } else {
    Serial.println("내 MAC 주소 읽기 실패");
  }

  Serial.print("로봇 타겟 MAC: ");
  Serial.println(macToString(targetMacAddress));

  Serial.print("ESP-NOW 채널: ");
  Serial.println(ESPNOW_CHANNEL);

  Serial.print("오디오 전송 상태: ");
  Serial.println(audioStreamingEnabled ? "ON" : "OFF");

  Serial.println("--------------------------------------");
  Serial.println("명령어:");
  Serial.println("STATUS");
  Serial.println("AUDIO=ON");
  Serial.println("AUDIO=OFF");
  Serial.println("CMD:FORWARD / BACKWARD / LEFT / RIGHT");
  Serial.println("CMD:TURN_LEFT / TURN_RIGHT / STOP");
  Serial.println("또는 vx,vy,omega (예: 0.5,0.0,0.0)");
  Serial.println("======================================");
  Serial.println();
}

// =====================================================
// LED 함수
// =====================================================
void ledPulse(unsigned long durationMs) {
  digitalWrite(LED_PIN, HIGH);
  ledIsOn = true;
  ledOffAt = millis() + durationMs;
}

void updateLed() {
  if (ledIsOn && millis() >= ledOffAt) {
    digitalWrite(LED_PIN, LOW);
    ledIsOn = false;
  }
}

// =====================================================
// 로봇 제어 (ESP-NOW)
// =====================================================
void sendRobotControl(float vx, float vy, float omega) {
  espNow.sendControl(vx, vy, omega);
  Serial.printf("[ESP-NOW] Vx:%.2f, Vy:%.2f, w:%.2f\n", vx, vy, omega);
}

bool parseMotorLine(const String& data, float& vx, float& vy, float& omega) {
  int firstComma = data.indexOf(',');
  int secondComma = data.indexOf(',', firstComma + 1);

  if (firstComma == -1 || secondComma == -1) {
    return false;
  }

  vx = data.substring(0, firstComma).toFloat();
  vy = data.substring(firstComma + 1, secondComma).toFloat();
  omega = data.substring(secondComma + 1).toFloat();
  return true;
}

bool mapVoiceCommandToControl(const String& cmd, float& vx, float& vy, float& omega) {
  vx = 0.0f;
  vy = 0.0f;
  omega = 0.0f;

  if (cmd == "CMD:FORWARD" || cmd == "FORWARD") {
    vx = VOICE_LINEAR_SPEED;
    return true;
  }
  if (cmd == "CMD:BACKWARD" || cmd == "BACKWARD") {
    vx = -VOICE_LINEAR_SPEED;
    return true;
  }
  if (cmd == "CMD:LEFT" || cmd == "LEFT") {
    vy = VOICE_LINEAR_SPEED;
    return true;
  }
  if (cmd == "CMD:RIGHT" || cmd == "RIGHT") {
    vy = -VOICE_LINEAR_SPEED;
    return true;
  }
  if (cmd == "CMD:TURN_LEFT" || cmd == "TURN_LEFT") {
    omega = VOICE_OMEGA_SPEED;
    return true;
  }
  if (cmd == "CMD:TURN_RIGHT" || cmd == "TURN_RIGHT") {
    omega = -VOICE_OMEGA_SPEED;
    return true;
  }
  if (cmd == "CMD:STOP" || cmd == "STOP") {
    return true;
  }

  return false;
}

bool isMotorLine(const String& line) {
  if (line.length() == 0) return false;
  if (line.startsWith("CMD:")) return false;
  if (line == "STATUS") return false;
  if (line == "AUDIO=ON" || line == "AUDIO=OFF") return false;

  int commaCount = 0;
  for (unsigned int i = 0; i < line.length(); i++) {
    char c = line.charAt(i);
    if (c == ',') commaCount++;
    else if (!(c == '.' || c == '-' || c == '+' || (c >= '0' && c <= '9') || c == ' ')) {
      return false;
    }
  }

  return commaCount == 2;
}

// =====================================================
// PC에서 받은 명령 처리
// =====================================================
void handleCommand(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;

  if (cmd == "STATUS") {
    printStatus();
    return;
  }

  if (cmd == "AUDIO=ON") {
    audioStreamingEnabled = true;
    Serial.println("[MIC] 오디오 전송 ON");
    return;
  }

  if (cmd == "AUDIO=OFF") {
    audioStreamingEnabled = false;
    Serial.println("[MIC] 오디오 전송 OFF");
    return;
  }

  if (isMotorLine(cmd)) {
    float vx = 0.0f;
    float vy = 0.0f;
    float omega = 0.0f;

    if (parseMotorLine(cmd, vx, vy, omega)) {
      Serial.print("[PC 모터 명령] ");
      Serial.println(cmd);
      sendRobotControl(vx, vy, omega);
    } else {
      Serial.println("[오류] vx,vy,omega 파싱 실패");
    }
    return;
  }

  float vx = 0.0f;
  float vy = 0.0f;
  float omega = 0.0f;

  if (mapVoiceCommandToControl(cmd, vx, vy, omega)) {
    Serial.print("[PC 음성 명령 → 모터] ");
    Serial.println(cmd);
    sendRobotControl(vx, vy, omega);
  } else if (cmd == "CMD:UNKNOWN") {
    Serial.println("[MIC] 인식되지 않은 음성 명령");
    return;
  } else {
    Serial.print("[MIC] 알 수 없는 명령: ");
    Serial.println(cmd);
    return;
  }

  if (cmd == "CMD:STOP" || cmd == "STOP") {
    ledPulse(800);
  } else {
    ledPulse(100);
  }
}

void readCommandFromPC() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();

    if (c == '\n') {
      handleCommand(commandBuffer);
      commandBuffer = "";
    } else if (c != '\r') {
      commandBuffer += c;

      if (commandBuffer.length() > 120) {
        commandBuffer = "";
      }
    }
  }
}

// =====================================================
// BOOT 버튼으로 상태 출력
// =====================================================
void checkBootButtonForStatus() {
  bool currentState = digitalRead(BOOT_BUTTON_PIN);

  if (lastBootButtonState == HIGH && currentState == LOW) {
    printStatus();
  }

  lastBootButtonState = currentState;
}

// =====================================================
// I2S 마이크 초기화
// =====================================================
void setupI2SMic() {
  i2s_config_t i2s_config = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 4,
    .dma_buf_len = CHUNK_SIZE,
    .use_apll = false,
    .tx_desc_auto_clear = false,
    .fixed_mclk = 0
  };

  i2s_pin_config_t pin_config = {
    .bck_io_num = I2S_SCK,
    .ws_io_num = I2S_WS,
    .data_out_num = I2S_PIN_NO_CHANGE,
    .data_in_num = I2S_SD
  };

  esp_err_t installResult = i2s_driver_install(I2S_NUM_0, &i2s_config, 0, NULL);
  if (installResult != ESP_OK) {
    Serial.print("[I2S] driver install 실패: ");
    Serial.println(installResult);
  }

  esp_err_t pinResult = i2s_set_pin(I2S_NUM_0, &pin_config);
  if (pinResult != ESP_OK) {
    Serial.print("[I2S] pin 설정 실패: ");
    Serial.println(pinResult);
  }

  i2s_zero_dma_buffer(I2S_NUM_0);
}

// =====================================================
// 오디오 전송 전용 태스크
// =====================================================
void serialTask(void *pvParameters) {
  int16_t sendBuffer[CHUNK_SIZE];

  while (true) {
    if (xQueueReceive(audioQueue, &sendBuffer, portMAX_DELAY) == pdTRUE) {
      if (!audioStreamingEnabled) {
        continue;
      }

      Serial.write(SYNC_WORD, 4);
      Serial.write((uint8_t*)sendBuffer, CHUNK_SIZE * sizeof(int16_t));
    }
  }
}

// =====================================================
// I2S 마이크 읽기
// =====================================================
void readI2SMicAndQueue() {
  size_t bytesRead = 0;

  esp_err_t result = i2s_read(
    I2S_NUM_0,
    (void*)i2sRawBuffer,
    CHUNK_SIZE * sizeof(int32_t),
    &bytesRead,
    portMAX_DELAY
  );

  if (result != ESP_OK || bytesRead == 0) {
    return;
  }

  int samplesRead = bytesRead / sizeof(int32_t);
  if (samplesRead > CHUNK_SIZE) samplesRead = CHUNK_SIZE;

  for (int i = 0; i < samplesRead; i++) {
    int32_t sample32 = i2sRawBuffer[i];

    int32_t sample16 = sample32 >> 14;

    sample16 = constrain(sample16, -32768, 32767);
    audioBuffer[i] = (int16_t)sample16;
  }

  for (int i = samplesRead; i < CHUNK_SIZE; i++) {
    audioBuffer[i] = 0;
  }

  // 큐가 가득 차면 오래된 청크를 버리고 최신 오디오만 유지
  if (uxQueueMessagesWaiting(audioQueue) >= 2) {
    int16_t discard[CHUNK_SIZE];
    xQueueReceive(audioQueue, &discard, 0);
  }

  xQueueSend(audioQueue, &audioBuffer, 0);
}

void setup() {
  delay(1000);

  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  pinMode(BOOT_BUTTON_PIN, INPUT_PULLUP);

  Serial.begin(460800);
  delay(500);

  printStatus();

  Serial.println("[MIC] 오디오 전송 기본값: ON");
  Serial.println("[MIC] 로봇 MAC: 30:76:F5:AA:2C:A4");
  Serial.println("[MIC] 시리얼 입력: CMD:... 또는 vx,vy,omega");
  Serial.println();

  setupI2SMic();

  bool espNowOk = espNow.begin(targetMacAddress, ESPNOW_CHANNEL);

  if (espNowOk) {
    Serial.println("[MIC] ESP-NOW 송신부 준비 완료");
    ledPulse(300);
  } else {
    Serial.println("[MIC] ESP-NOW 초기화 실패");
    for (int i = 0; i < 5; i++) {
      digitalWrite(LED_PIN, HIGH);
      delay(100);
      digitalWrite(LED_PIN, LOW);
      delay(100);
    }
  }

  audioQueue = xQueueCreate(2, CHUNK_SIZE * sizeof(int16_t));

  if (audioQueue == NULL) {
    Serial.println("[오류] audioQueue 생성 실패");
  }

  xTaskCreatePinnedToCore(
    serialTask,
    "Serial Task",
    10000,
    NULL,
    1,
    NULL,
    0
  );
}

void loop() {
  readCommandFromPC();
  checkBootButtonForStatus();
  updateLed();

  espNow.update();

  readI2SMicAndQueue();
}
