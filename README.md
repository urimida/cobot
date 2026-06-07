# Cobot — 한국어 음성·비전 협동 로봇

병원 환경을 가정한 **메카넘휠 모바일 로봇 + 매니퓰레이터** 제어 시스템입니다.
한국어 음성 명령(Whisper STT), YOLO 객체 인식, ArUco 마커 측위를 결합해
"약국으로 가", "곰인형 잡아줘", "정면 봐줘" 같은 자연어 명령으로 로봇을 움직입니다.

PC ↔ ESP32 ↔ ESP32 (모바일 로봇 / 매니퓰레이터 / 서보 헤드) 가 ESP-NOW 무선으로 묶여 있습니다.

---

## 주요 기능

- **한국어 STT** — `faster-whisper` 기반 명령 인식 (속도 우선/정확도 우선 모드 전환 가능)
- **자연어 명령 파서** — "앞으로", "뒤로 한바퀴", "약국으로", "곰인형 잡아줘" 등 다양한 표현 매핑
- **ArUco 마커 측위** — 4개의 코너 마커(0~3번) + 로봇 마커(4번)로 실제 좌표 계산
- **YOLO 장애물 회피 / 객체 추적** — `ultralytics` YOLOv8 모델로 80개 COCO 클래스 인식
- **매니퓰레이터 시퀀스 제어** — 잡기(picking) / 내려놓기(placing) 동작 명령 전송
- **수동 클릭 이동 모드** — `robot_click.py` 에서 카메라 화면 클릭으로 즉시 이동

---

## 디렉터리 구조

```
stt-robot/
├─ cobot.py                  # 메인: STT + YOLO + ArUco + 모터/매니퓰레이터 제어
├─ robot_click.py            # 카메라 클릭만으로 로봇 이동시키는 단순 버전
├─ camera-setup.py           # 체스보드로 카메라 내부파라미터(intrinsic) 캘리브레이션
├─ serial_motor_test.py      # ESP-NOW 브릿지가 잘 동작하는지 30회 송신 테스트
├─ requirements.txt          # Python 의존성
├─ cobot-setup/              # 마이크 ESP32 (INMP441 I2S → PC, PC명령 → ESP-NOW)
│  ├─ cobot-setup.ino
│  ├─ EspNowManager.{h,cpp}
│  └─ stt_whispertest_esp32*.py   # 초기 단독 STT 테스트 스크립트
├─ espnow-bridge/            # 메인 모터 브릿지 ESP32 (USB Serial 115200 → ESP-NOW)
│  └─ espnow-bridge.ino
└─ servo_receiver/           # 서보(헤드) 수신 ESP32
   ├─ servo_receiver.ino
   └─ EspNowManager.{h,cpp}
```

---

## 하드웨어 구성

| 역할 | MCU | 통신 |
| --- | --- | --- |
| 마이크 송신부 | ESP32 + INMP441 (I2S) | USB Serial(460800) ↔ PC, ESP-NOW |
| 모터 브릿지 | ESP32 | USB Serial(115200) ↔ PC, ESP-NOW |
| 메카넘 모바일 로봇 | ESP32 | ESP-NOW 수신 |
| 매니퓰레이터 | ESP32 | ESP-NOW 수신 |
| 서보 헤드 | ESP32 + MG90S | ESP-NOW 수신 |
| 카메라 | USB Webcam | OpenCV |

> 코드 안의 MAC 주소(`30:76:F5:AA:2C:A4` 등)는 본인 보드에 맞게 수정하세요.

---

## 설치

### 1. Python 환경

Python 3.10+ 권장 (Windows 기준).

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

`pyaudio` 가 Windows에서 휠 설치 실패 시 — Visual C++ Build Tools 설치 또는
[`pipwin install pyaudio`](https://pypi.org/project/pipwin/) 사용을 권장합니다.

YOLO 가중치(`yolov8n.pt`)는 `ultralytics` 가 최초 실행 시 자동으로 내려받습니다.

### 2. ESP32 펌웨어

Arduino IDE (또는 PlatformIO) 에서 각각 업로드합니다.

- `cobot-setup/cobot-setup.ino` → 마이크 ESP32
- `espnow-bridge/espnow-bridge.ino` → 모터 브릿지 ESP32
- `servo_receiver/servo_receiver.ino` → 서보 ESP32

ESP-NOW 채널과 타겟 MAC을 자기 보드 환경에 맞게 수정하세요.

### 3. 카메라 캘리브레이션

`camera-setup.py` 를 실행해 9×6 체스보드로 10장 이상 캡처 후 Enter.
출력된 `camera_matrix` / `dist_coeffs` 값을 `cobot.py` , `robot_click.py` 에 반영합니다.

---

## 실행

### 메인 (음성 + 비전 + 모터)

```powershell
$env:MOTOR_PORT="COM3"      # 모터 브릿지 ESP32 포트
$env:MIC_PORT="COM10"       # 마이크 ESP32 포트
python cobot.py
```

### 카메라 클릭으로만 이동

```powershell
$env:SERIAL_PORT="COM3"
python robot_click.py
```

### 시리얼 동작 확인

```powershell
$env:MOTOR_PORT="COM3"
python serial_motor_test.py
```

---

## 자주 쓰는 환경변수

| 변수 | 기본값 | 설명 |
| --- | --- | --- |
| `MOTOR_PORT` | `COM3` | 모터 브릿지 ESP32 시리얼 포트 |
| `MIC_PORT` | `COM10` | 마이크 ESP32 시리얼 포트 |
| `ENABLE_STT` | `1` | STT 사용 여부 |
| `STT_FAST` | `1` | 1=속도 우선(beam 1), 0=정확도 우선 |
| `STT_MODEL_SIZE` | `small` | `tiny` / `base` / `small` / `medium` |
| `ENABLE_YOLO` | `1` | YOLO 객체 인식 사용 여부 |
| `YOLO_MODEL` | `yolov8n.pt` | `yolov8s.pt`, `yolov8m.pt` 등으로 교체 가능 |
| `ENABLE_OBSTACLE_AVOIDANCE` | `1` | 장애물 회피 사용 여부 |
| `OBSTACLE_BRAKE_RADIUS` | `30.0` | 이 거리(cm) 이내 장애물이면 즉시 정지 |

---

## 명령 예시

- 이동 : "앞으로", "뒤로", "왼쪽", "오른쪽", "정면", "멈춰"
- 회전 : "한바퀴 돌아", "180도 회전", "왼쪽으로 90도"
- 마커 이동 : "간호사실로 가", "약국으로", "1번 병실 가줘", "수술실로 이동"
- 객체 이동 : "곰인형한테 가", "노트북 옆으로"
- 매니퓰레이터 : "잡아줘", "내려놔줘", "집어줘"

---

## 라이선스

MIT (필요 시 LICENSE 파일을 추가해 명시).
