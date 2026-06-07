#include <Arduino.h>
#include <WiFi.h>
#include <esp_wifi.h>
#include <Preferences.h>
#include <ESP32Servo.h>
#include "EspNowManager.h"

// =====================================================
// ESP-NOW 서보모터 수신부 코드
// - 마이크 ESP32로부터 CMD:TURN_LEFT / CMD:TURN_RIGHT 수신
// - GPIO 18번으로 MG90S 서보모터 제어
// - STATUS / TARGET=... / LEFT / RIGHT / CENTER 지원
// =====================================================

// -----------------------------
// 서보 설정
// -----------------------------
#define SERVO_PIN 18

Servo headServo;

const int SERVO_CENTER = 90;
const int SERVO_LEFT   = 45;
const int SERVO_RIGHT  = 135;

int currentAngle = SERVO_CENTER;

// -----------------------------
// LED / BOOT 버튼 설정
// -----------------------------
#define LED_PIN 2
#define BOOT_BUTTON_PIN 0

bool lastBootButtonState = HIGH;

// -----------------------------
// ESP-NOW 설정
// -----------------------------
EspNowManager espNow;
static const int ESPNOW_CHANNEL = 13;

// 서보 ESP32의 타겟은 "마이크 ESP32의 MAC 주소"
uint8_t targetMacAddress[] = {0x84, 0x1F, 0xE8, 0x32, 0xCE, 0x90};

// MAC 저장용
Preferences prefs;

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

bool parseMacAddress(String text, uint8_t *mac) {
  text.trim();
  text.replace("-", ":");

  int values[6];

  int result = sscanf(
    text.c_str(),
    "%x:%x:%x:%x:%x:%x",
    &values[0], &values[1], &values[2],
    &values[3], &values[4], &values[5]
  );

  if (result != 6) return false;

  for (int i = 0; i < 6; i++) {
    if (values[i] < 0 || values[i] > 255) return false;
    mac[i] = (uint8_t)values[i];
  }

  return true;
}

void loadTargetMacFromMemory() {
  prefs.begin("espnow", false);

  if (prefs.getBytesLength("target") == 6) {
    prefs.getBytes("target", targetMacAddress, 6);
  }
}

void saveTargetMacToMemory() {
  prefs.putBytes("target", targetMacAddress, 6);
}

void printStatus() {
  uint8_t myMac[6] = {0};

  bool macOk = getStaMac(myMac);

  Serial.println();
  Serial.println("========== SERVO ESP32 STATUS ==========");

  if (macOk) {
    Serial.print("내 MAC 주소: ");
    Serial.println(macToString(myMac));
  } else {
    Serial.println("내 MAC 주소 읽기 실패");
  }

  Serial.print("타겟 MAC 주소: ");
  Serial.println(macToString(targetMacAddress));

  Serial.print("ESP-NOW 채널: ");
  Serial.println(ESPNOW_CHANNEL);

  Serial.println("----------------------------------------");
  Serial.println("명령어:");
  Serial.println("STATUS");
  Serial.println("TARGET=AA:BB:CC:DD:EE:FF");
  Serial.println("LEFT");
  Serial.println("RIGHT");
  Serial.println("CENTER");
  Serial.println("----------------------------------------");
  Serial.println("예시:");
  Serial.println("TARGET=84:1F:E8:32:CE:90");
  Serial.println("========================================");
  Serial.println();
}

void changeTargetMac(uint8_t *newMac) {
  memcpy(targetMacAddress, newMac, 6);
  saveTargetMacToMemory();

  bool ok = espNow.changePeer(targetMacAddress);

  Serial.println();
  Serial.println("[SERVO] 타겟 MAC 변경");
  Serial.print("새 타겟 MAC 주소: ");
  Serial.println(macToString(targetMacAddress));

  if (ok) {
    Serial.println("ESP-NOW peer 변경 성공");
  } else {
    Serial.println("ESP-NOW peer 변경 실패");
    Serial.println("그래도 MAC 주소는 저장됨. 리셋 후 다시 확인해봐.");
  }

  Serial.println("저장 완료. 리셋해도 유지됨.");
  Serial.println();
}

// =====================================================
// 서보 부드럽게 이동
// =====================================================
void moveServoSmooth(int targetAngle) {
  targetAngle = constrain(targetAngle, 0, 180);

  if (targetAngle == currentAngle) return;

  int step = (targetAngle > currentAngle) ? 1 : -1;

  while (currentAngle != targetAngle) {
    currentAngle += step;
    headServo.write(currentAngle);
    delay(8);
  }
}

// =====================================================
// Serial Monitor 명령 처리
// =====================================================
void handleSerialDebugCommand() {
  static String serialBuffer = "";

  while (Serial.available() > 0) {
    char c = (char)Serial.read();

    if (c == '\n') {
      serialBuffer.trim();

      if (serialBuffer.length() > 0) {
        if (serialBuffer == "STATUS") {
          printStatus();
        }
        else if (serialBuffer.startsWith("TARGET=")) {
          String macText = serialBuffer.substring(7);

          uint8_t newMac[6];
          if (parseMacAddress(macText, newMac)) {
            changeTargetMac(newMac);
          } else {
            Serial.println("[오류] MAC 주소 형식이 잘못됨");
            Serial.println("예: TARGET=84:1F:E8:32:CE:90");
          }
        }
        else if (serialBuffer == "LEFT") {
          Serial.println("[수동 테스트] LEFT");
          moveServoSmooth(SERVO_LEFT);
        }
        else if (serialBuffer == "RIGHT") {
          Serial.println("[수동 테스트] RIGHT");
          moveServoSmooth(SERVO_RIGHT);
        }
        else if (serialBuffer == "CENTER") {
          Serial.println("[수동 테스트] CENTER");
          moveServoSmooth(SERVO_CENTER);
        }
        else {
          Serial.print("[알 수 없는 시리얼 명령] ");
          Serial.println(serialBuffer);
        }
      }

      serialBuffer = "";
    }
    else if (c != '\r') {
      serialBuffer += c;

      if (serialBuffer.length() > 100) {
        serialBuffer = "";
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
// ESP-NOW 명령 처리
// =====================================================
void handleCommand(String cmd) {
  cmd.trim();

  Serial.print("[ESP-NOW 수신] ");
  Serial.println(cmd);

  digitalWrite(LED_PIN, HIGH);

  if (cmd == "CMD:TURN_LEFT" || cmd == "TURN_LEFT") {
    Serial.println("왼쪽으로 회전");
    moveServoSmooth(SERVO_LEFT);
  }
  else if (cmd == "CMD:TURN_RIGHT" || cmd == "TURN_RIGHT") {
    Serial.println("오른쪽으로 회전");
    moveServoSmooth(SERVO_RIGHT);
  }
  else if (cmd == "CMD:CENTER" || cmd == "CENTER") {
    Serial.println("정면");
    moveServoSmooth(SERVO_CENTER);
  }
  else if (cmd == "CMD:STOP" || cmd == "STOP") {
    Serial.println("정지 / 정면 복귀");
    moveServoSmooth(SERVO_CENTER);
  }
  else if (cmd == "CMD:LEFT" || cmd == "LEFT") {
    Serial.println("LEFT 명령 수신 → 왼쪽 서보");
    moveServoSmooth(SERVO_LEFT);
  }
  else if (cmd == "CMD:RIGHT" || cmd == "RIGHT") {
    Serial.println("RIGHT 명령 수신 → 오른쪽 서보");
    moveServoSmooth(SERVO_RIGHT);
  }
  else {
    Serial.println("알 수 없는 명령");
  }

  delay(80);
  digitalWrite(LED_PIN, LOW);
}

void setup() {
  delay(1000);

  Serial.begin(115200);
  delay(500);

  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  pinMode(BOOT_BUTTON_PIN, INPUT_PULLUP);

  WiFi.mode(WIFI_STA);
  delay(300);

  loadTargetMacFromMemory();
  printStatus();

  headServo.setPeriodHertz(50);
  headServo.attach(SERVO_PIN, 500, 2400);
  headServo.write(SERVO_CENTER);
  currentAngle = SERVO_CENTER;

  delay(500);

  bool espNowOk = espNow.begin(targetMacAddress, ESPNOW_CHANNEL);

  if (espNowOk) {
    Serial.println("[SERVO] ESP-NOW 수신부 준비 완료");
    digitalWrite(LED_PIN, HIGH);
    delay(300);
    digitalWrite(LED_PIN, LOW);
  } else {
    Serial.println("[SERVO] ESP-NOW 초기화 실패");
    for (int i = 0; i < 5; i++) {
      digitalWrite(LED_PIN, HIGH);
      delay(100);
      digitalWrite(LED_PIN, LOW);
      delay(100);
    }
  }

  Serial.println();
  Serial.println("수동 서보 테스트 명령:");
  Serial.println("LEFT");
  Serial.println("RIGHT");
  Serial.println("CENTER");
  Serial.println();
}

void loop() {
  handleSerialDebugCommand();
  checkBootButtonForStatus();

  espNow.update();

  char rxBuffer[ESP_NOW_MAX_STR_LEN];

  if (espNow.receive(rxBuffer)) {
    handleCommand(String(rxBuffer));
  }
}