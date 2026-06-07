#include <Arduino.h>
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>

// =====================================================
// ESP-NOW 시리얼 브릿지
// PC cobot.py -> USB Serial 115200 -> ESP-NOW
//   vx,vy,omega                      -> 메카넘 (기본 MAC)
//   M,<cmd>                          -> 매니퓰 (기본 MAC, baseAngle=90 기본)
//   M,<mac>,<cmd>                    -> 매니퓰 (MAC 지정, baseAngle=90 기본)
//   M,<baseAngle>,<cmd>              -> 매니퓰 (기본 MAC, baseAngle 지정)
//   M,<mac>,<baseAngle>,<cmd>        -> 매니퓰 (MAC + baseAngle 둘 다 지정)
// cobot-setup.ino 와 별개! 이 스케치만 업로드하세요.
// =====================================================

typedef struct struct_message {
  float vx;
  float vy;
  float omega;
} struct_message;

struct_message controlData;

// 매니퓰레이터 수신부 구조체와 동일해야 함 (반드시 순서·타입 일치!)
typedef struct manip_message {
  int baseAngle;   // 첫 번째: 0번 모터(좌우) 각도
  int cmdNumber;   // 두 번째: 시나리오 번호 (51 내려 / 52 집어 등)
} __attribute__((packed)) manip_message;

manip_message manipData;

// 메카넘휠 ESP32 MAC
uint8_t motorMac[] = {0x30, 0x76, 0xf5, 0xaa, 0x2c, 0xa4};
// 매니퓰레이터 ESP32 MAC (기본)
uint8_t manipDefaultMac[] = {0x30, 0x76, 0xf5, 0xaa, 0x2b, 0xcc};

void OnDataSent(const uint8_t *mac_addr, esp_now_send_status_t status) {
  if (status != ESP_NOW_SEND_SUCCESS) {
    Serial.println("[ESP-NOW] Fail");
  }
}

bool parseMacString(const String &macStr, uint8_t *outMac) {
  int values[6];
  if (sscanf(macStr.c_str(), "%x:%x:%x:%x:%x:%x",
             &values[0], &values[1], &values[2],
             &values[3], &values[4], &values[5]) != 6) {
    return false;
  }
  for (int i = 0; i < 6; i++) {
    outMac[i] = (uint8_t)values[i];
  }
  return true;
}

bool ensurePeer(const uint8_t *mac) {
  if (esp_now_is_peer_exist(mac)) {
    return true;
  }

  esp_now_peer_info_t peerInfo;
  memset(&peerInfo, 0, sizeof(peerInfo));
  memcpy(peerInfo.peer_addr, mac, 6);
  peerInfo.channel = 1;
  peerInfo.encrypt = false;

  esp_err_t result = esp_now_add_peer(&peerInfo);
  return (result == ESP_OK || result == ESP_ERR_ESPNOW_EXIST);
}

bool sendManipCommand(const uint8_t *mac, int baseAngle, int cmd) {
  if (!ensurePeer(mac)) {
    Serial.println("[ESP-NOW] Failed to add manip peer");
    return false;
  }

  // 각도 안전 클램프
  if (baseAngle < 0)   baseAngle = 0;
  if (baseAngle > 180) baseAngle = 180;

  manipData.baseAngle = baseAngle;
  manipData.cmdNumber = cmd;

  esp_err_t result = esp_now_send(mac, (uint8_t *)&manipData, sizeof(manipData));
  if (result != ESP_OK) {
    Serial.printf("[ESP-NOW] manip send err %d\n", result);
    return false;
  }

  Serial.printf("[TX-M] %02X:%02X:%02X:%02X:%02X:%02X baseAngle=%d cmdNumber=%d (%uB)\n",
                mac[0], mac[1], mac[2], mac[3], mac[4], mac[5],
                baseAngle, cmd, (unsigned)sizeof(manipData));
  return true;
}

void setup() {
  Serial.begin(115200);

  WiFi.mode(WIFI_STA);
  WiFi.disconnect();

  esp_wifi_set_promiscuous(true);
  esp_wifi_set_channel(1, WIFI_SECOND_CHAN_NONE);
  esp_wifi_set_promiscuous(false);

  if (esp_now_init() != ESP_OK) {
    Serial.println("Error initializing ESP-NOW");
    return;
  }

  esp_now_register_send_cb((esp_now_send_cb_t)OnDataSent);

  ensurePeer(motorMac);
  ensurePeer(manipDefaultMac);

  Serial.println("ESP-NOW bridge ready (115200)");
  Serial.println("Motor:  vx,vy,omega");
  Serial.println("Manip:  M,<cmd>");
  Serial.println("        M,<mac>,<cmd>");
  Serial.println("        M,<baseAngle>,<cmd>");
  Serial.println("        M,<mac>,<baseAngle>,<cmd>");
}

// 문자열을 콤마 단위로 토큰 배열로 분해 (최대 4토큰)
int splitTokens(const String &s, String *tokens, int maxTokens) {
  int count = 0;
  int start = 0;
  int idx;
  while ((idx = s.indexOf(',', start)) != -1 && count < maxTokens - 1) {
    tokens[count++] = s.substring(start, idx);
    start = idx + 1;
  }
  if (count < maxTokens) {
    tokens[count++] = s.substring(start);
  }
  return count;
}

void loop() {
  if (Serial.available() > 0) {
    String data = Serial.readStringUntil('\n');
    data.trim();

    if (data.length() == 0) return;

    if (data.startsWith("M,")) {
      String rest = data.substring(2);

      uint8_t targetMac[6];
      memcpy(targetMac, manipDefaultMac, 6);
      int baseAngle = 90;   // 기본 정면
      int cmd = 0;

      // 토큰 개수와 콜론 유무로 형식 판별
      String tokens[4];
      int nTokens = splitTokens(rest, tokens, 4);
      bool hasMac = (tokens[0].indexOf(':') >= 0);

      if (nTokens == 1) {
        // M,<cmd>
        cmd = tokens[0].toInt();
      } else if (nTokens == 2 && hasMac) {
        // M,<mac>,<cmd>
        if (!parseMacString(tokens[0], targetMac)) {
          Serial.println("Bad MAC in M command");
          return;
        }
        cmd = tokens[1].toInt();
      } else if (nTokens == 2 && !hasMac) {
        // M,<baseAngle>,<cmd>
        baseAngle = tokens[0].toInt();
        cmd = tokens[1].toInt();
      } else if (nTokens == 3 && hasMac) {
        // M,<mac>,<baseAngle>,<cmd>   (cobot.py의 표준 포맷)
        if (!parseMacString(tokens[0], targetMac)) {
          Serial.println("Bad MAC in M command");
          return;
        }
        baseAngle = tokens[1].toInt();
        cmd = tokens[2].toInt();
      } else {
        Serial.println("Bad M format. Use one of:");
        Serial.println("  M,<cmd>");
        Serial.println("  M,<mac>,<cmd>");
        Serial.println("  M,<baseAngle>,<cmd>");
        Serial.println("  M,<mac>,<baseAngle>,<cmd>");
        return;
      }

      sendManipCommand(targetMac, baseAngle, cmd);
      return;
    }

    int firstComma = data.indexOf(',');
    int secondComma = data.indexOf(',', firstComma + 1);

    if (firstComma != -1 && secondComma != -1) {
      controlData.vx = data.substring(0, firstComma).toFloat();
      controlData.vy = data.substring(firstComma + 1, secondComma).toFloat();
      controlData.omega = data.substring(secondComma + 1).toFloat();

      if (!ensurePeer(motorMac)) {
        Serial.println("[ESP-NOW] Failed to add motor peer");
        return;
      }

      esp_now_send(motorMac, (uint8_t *)&controlData, sizeof(controlData));

      Serial.printf("[TX] Vx:%.2f, Vy:%.2f, w:%.2f\n",
                    controlData.vx, controlData.vy, controlData.omega);
    } else {
      Serial.println("Bad format. Motor: vx,vy,omega | Manip: M,<cmd>");
    }
  }
}
