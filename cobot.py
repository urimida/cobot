import os
import re
import difflib
import cv2
import cv2.aruco as aruco
import math
import queue
import serial
import threading
import time
from collections import deque

import numpy as np

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# --- 시리얼 (ESP32 2개 분리) ---
# 모터 ESP: espnow-bridge.ino @ 115200
# 마이크 ESP: cobot-setup.ino @ 460800
MOTOR_PORT = os.environ.get("MOTOR_PORT", os.environ.get("SERIAL_PORT", "COM3"))
MIC_PORT = os.environ.get("MIC_PORT", "COM10")
MOTOR_BAUD = 115200
MIC_BAUD = 460800

ENABLE_STT = os.environ.get("ENABLE_STT", "1") == "1"
# 1이면 명령 인식 속도 우선 (beam 1, 짧은 pre-roll). 0이면 정확도 우선
STT_FAST = os.environ.get("STT_FAST", "1") == "1"

RATE = 16000
CHUNK = 512
CHUNK_SECONDS = CHUNK / RATE
# 말이 끝난 뒤 이 시간만큼 조용하면 녹음 종료 (짧을수록 명령 반응 빠름)
SILENCE_DURATION = float(os.environ.get("SILENCE_DURATION", "0.3" if STT_FAST else "0.4"))
MIN_AUDIO_SECONDS = float(os.environ.get("MIN_AUDIO_SECONDS", "0.35"))
MAX_AUDIO_SECONDS = float(os.environ.get("MAX_AUDIO_SECONDS", "3.5"))
# Whisper 입력 한도 — 짧으면 앞부분 잘려 환각이 생김. 짧은 프롬프트면 4초 안전.
STT_MAX_AUDIO_SECONDS = float(os.environ.get("STT_MAX_AUDIO_SECONDS", "4.0"))
CHUNK_BYTES = CHUNK * 2
SYNC_HEADER = b"\xaa\x55\xaa\x55"
# 시리얼에 이만큼 이상 쌓이면 오래된 오디오를 버리고 최신으로 맞춤 (~6청크 ≈ 0.2초)
MAX_SERIAL_LAG_BYTES = CHUNK_BYTES * 6
# 연속 N청크(≈32ms) 이상 크면 말 시작, 조용한 청크가 M개면 말 끝
SPEECH_START_CHUNKS = max(1, int(os.environ.get("SPEECH_START_CHUNKS", "2")))
SPEECH_END_SILENCE_CHUNKS = max(
    3,
    int(os.environ.get("SPEECH_END_SILENCE_CHUNKS", "0"))
    or round(SILENCE_DURATION / CHUNK_SECONDS),
)
MIN_SPEECH_CHUNKS = max(1, round(MIN_AUDIO_SECONDS / CHUNK_SECONDS))
MAX_SPEECH_CHUNKS = max(MIN_SPEECH_CHUNKS, round(MAX_AUDIO_SECONDS / CHUNK_SECONDS))

MODEL_SIZE = os.environ.get("STT_MODEL_SIZE", "small")
COMPUTE_TYPE = os.environ.get("STT_COMPUTE_TYPE", "int8")
STT_BEAM_SIZE = int(os.environ.get("STT_BEAM_SIZE", "3" if STT_FAST else "5"))

# Whisper initial_prompt는 짧게 (길면 position 448 초과). 명령 해석은 parse_voice_command가 담당.
STT_PROMPT = os.environ.get(
    "STT_PROMPT",
    "로봇 명령. 앞으로 뒤로 왼쪽 오른쪽, 정면, 회전, 멈춰, 잡아줘, 내려놔줘.",
)
# HOTWORDS는 출력에 안 섞이므로 길게 써도 환각 안 일어남 (인식 보강용)
STT_HOTWORDS = os.environ.get(
    "STT_HOTWORDS",
    # 마커 (병원 장소)
    "0번,1번,2번,3번,간호사실,간호사,약국,조제실,병실,수술실,환자실,1번 병실,"
    # 병원 물체
    "약병,수액,링거,주사제,차트,처방전,서류,환자,의사,간호사,호출벨,"
    # 일반 물체
    "거북이,사람,의자,컵,노트북,책,가방,강아지,고양이,병,침대,식탁,"
    "텔레비전,냉장고,휴대폰,화분,곰인형,핸드백,리모컨,꽃병,시계,가위,칫솔,"
    # 동작
    "앞으로,뒤로,왼쪽,오른쪽,정면,회전,멈춰,정지,한바퀴,두바퀴,360도,180도,90도,"
    # 매니퓰레이터 단발 (잡아=51, 내려놔=52)
    "잡아,잡아줘,잡아라,내려놔,내려놔줘,내려놓아,내려놓아줘,놓아줘,놔줘,"
    # 매니퓰레이터 시퀀스
    "집어,집어줘,집어라,픽업,들어,들어줘,들어올려,주워,주워줘",
)

# 마커 별명 — 키워드가 들어가면 해당 마커로 이동.
# Whisper 흔한 오인식(고기/거부기/거뿍이/두기 등)도 포함.
# 병원 컨텍스트 마커 매핑 (0~3번을 병원 장소로). 환경에 맞춰 자유롭게 바꿔 쓰세요.
MARKER_PRIMARY_NAMES = {
    0: "간호사실",
    1: "약국",
    2: "1번 병실",
    3: "수술실",
}
MARKER_ALIASES = {
    0: [
        "간호사실", "간호사", "간호스테이션", "스테이션",
        "간호사실로", "간호사실에", "간호사실까지",
        "데스크", "안내데스크",
    ],
    1: [
        "약국", "조제실", "약제실", "약제부", "약품실",
        "약국으로", "약국에", "약국까지",
    ],
    2: [
        "1번 병실", "일번병실", "병실", "환자실",
        "1호실", "일호실", "원룸", "병동",
        "1번병실로", "병실로", "병실까지",
        # 거북이 별명 (인기 별명 유지)
        "거북이", "거북", "터틀", "거북아",
    ],
    3: [
        "수술실", "수술방", "오피", "OR",
        "수술실로", "수술실에", "수술실까지",
        "처치실",
    ],
}

ENABLE_AUDIO_MONITOR = os.environ.get("ENABLE_AUDIO_MONITOR", "1") == "1"
DEBUG_MOTOR = os.environ.get("DEBUG_MOTOR", "0") == "1"

# --- YOLO (물체 인식 + 장애물 회피) ---
ENABLE_YOLO = os.environ.get("ENABLE_YOLO", "1") == "1"
# 정확도 부족하면 yolov8s.pt / yolov8m.pt 로 환경변수 변경 (다운로드 자동).
YOLO_MODEL = os.environ.get("YOLO_MODEL", "yolov8n.pt")
# 작은/투명 물체(병, 컵 등)도 잡히도록 conf 낮춤. 오검출 너무 많으면 0.25/0.30으로 올리세요.
YOLO_CONF = float(os.environ.get("YOLO_CONF", "0.18"))
YOLO_INTERVAL = max(1, int(os.environ.get("YOLO_INTERVAL", "2")))  # N프레임마다 추론
# 640이 기본 학습 크기 — 큰 입력일수록 작은 물체 정확도↑. 느리면 640/480으로 줄이세요.
YOLO_IMG_SIZE = int(os.environ.get("YOLO_IMG_SIZE", "960"))
# 로봇이 이 거리 이내 장애물을 만나면 즉시 정지
OBSTACLE_BRAKE_RADIUS = float(os.environ.get("OBSTACLE_BRAKE_RADIUS", "30.0"))
# 이 거리부터 감속 시작
OBSTACLE_SLOW_RADIUS = float(os.environ.get("OBSTACLE_SLOW_RADIUS", "55.0"))
# 회피할 클래스 — "all"이면 검출된 모든 COCO 80 클래스를 장애물로 취급
_OBSTACLE_CLASSES_RAW = os.environ.get("OBSTACLE_CLASSES", "all").strip()
if _OBSTACLE_CLASSES_RAW.lower() in ("all", "*", ""):
    OBSTACLE_CLASSES = None
else:
    OBSTACLE_CLASSES = {c.strip() for c in _OBSTACLE_CLASSES_RAW.split(",") if c.strip()}
# 장애물 회피 자체를 끄는 스위치 — 디버깅·테스트 시 "0"으로.
# YOLO가 로봇 본체/박스/마커 등을 장애물로 오인해 명령이 묵묵히 막힐 때 유용.
ENABLE_OBSTACLE_AVOIDANCE = os.environ.get("ENABLE_OBSTACLE_AVOIDANCE", "1") == "1"
# 로봇 중심으로부터 이 거리(cm) 이내의 YOLO 검출은 "자기 자신"으로 간주해 무시.
# 로봇 위의 박스/마커를 cell phone, book 등으로 오인하는 false positive 차단용.
# 매니퓰레이터까지 포함된 로봇 footprint(메카넘 휠 포함)보다 약간 크게 잡으면 됨.
ROBOT_SELF_EXCLUSION_RADIUS = float(os.environ.get("ROBOT_SELF_EXCLUSION_RADIUS", "45.0"))
# 또 다른 self 판정: YOLO bbox 안에 로봇 마커 픽셀이 들어 있으면 self로 본다.
# 매니퓰레이터까지 합쳐 한 덩어리로 잡힌 큰 bbox(airplane, boat 등) 차단에 효과적.
ROBOT_SELF_USE_BBOX_CONTAINS = os.environ.get("ROBOT_SELF_USE_BBOX_CONTAINS", "1") == "1"
# 실내 로봇 환경에서 거의 등장하지 않으면서 로봇/매니퓰을 자주 오인하는 클래스.
# 이 클래스들은 항상 장애물 후보에서 제외(원하면 ROBOT_SELF_ALWAYS_IGNORE="" 로 비활성).
ROBOT_SELF_ALWAYS_IGNORE = {
    c.strip() for c in os.environ.get(
        "ROBOT_SELF_ALWAYS_IGNORE",
        "airplane,boat,train,bus,truck,kite,skateboard,surfboard,bear,zebra,giraffe,elephant",
    ).split(",") if c.strip()
}

# 한국어 음성 → COCO 클래스 (음성으로 "X한테 가") — COCO 80 클래스 전체
OBJECT_ALIASES = {
    "person": [
        "사람", "사람한테", "사람으로", "사람에게", "유저", "인간",
        # 병원 컨텍스트
        "의사", "의사선생", "의사선생님", "선생님",
        "간호사", "간호사님",
        "환자", "환자분", "보호자",
    ],
    "bicycle": ["자전거", "바이크"],
    "car": ["자동차", "승용차", "차량"],
    "motorcycle": ["오토바이", "모터사이클"],
    "airplane": ["비행기", "항공기"],
    "bus": ["버스"],
    "train": ["기차", "열차"],
    "truck": ["트럭", "화물차"],
    "boat": ["보트", "선박", "배"],
    "traffic light": ["신호등", "교통신호"],
    "fire hydrant": ["소화전"],
    "stop sign": ["정지표지", "스탑사인"],
    "parking meter": ["주차미터기"],
    "bench": ["벤치", "긴의자"],
    "bird": ["새", "조류"],
    "cat": ["고양이", "냥이", "야옹이"],
    "dog": ["강아지", "멍멍이", "개"],
    "horse": ["말"],
    "sheep": ["양"],
    "cow": ["젖소", "암소", "수소", "소"],
    "elephant": ["코끼리"],
    "bear": ["곰"],
    "zebra": ["얼룩말"],
    "giraffe": ["기린"],
    "backpack": [
        "백팩", "책가방", "가방",
        # 병원 컨텍스트
        "구급가방", "응급가방",
    ],
    "umbrella": ["우산"],
    "handbag": ["핸드백", "손가방"],
    "tie": ["넥타이"],
    "suitcase": ["캐리어", "여행가방", "슈트케이스"],
    "frisbee": ["프리스비", "원반"],
    "skis": ["스키"],
    "snowboard": ["스노보드", "스노우보드"],
    "sports ball": ["공", "스포츠공", "축구공", "농구공"],
    "kite": ["연"],
    "baseball bat": ["야구배트", "야구방망이", "방망이"],
    "baseball glove": ["야구글러브", "글러브"],
    "skateboard": ["스케이트보드"],
    "surfboard": ["서핑보드"],
    "tennis racket": ["테니스라켓", "라켓"],
    "bottle": [
        "물병", "음료수병", "병",
        # 병원 컨텍스트
        "약병", "약통", "수액", "수액병", "링거", "링거병",
        "주사제", "약물병", "음료병",
    ],
    "wine glass": ["와인잔", "와인글라스"],
    "cup": [
        "컵", "잔", "머그",
        # 병원 컨텍스트
        "약컵", "복용컵", "복약컵",
    ],
    "fork": ["포크"],
    "knife": ["식칼", "부엌칼", "나이프", "칼"],
    "spoon": ["숟가락", "스푼"],
    "bowl": ["그릇", "보울", "사발"],
    "banana": ["바나나"],
    "apple": ["사과"],
    "sandwich": ["샌드위치"],
    "orange": ["오렌지", "귤"],
    "broccoli": ["브로콜리"],
    "carrot": ["당근"],
    "hot dog": ["핫도그"],
    "pizza": ["피자"],
    "donut": ["도넛", "도너츠"],
    "cake": ["케이크", "케익"],
    "chair": ["의자"],
    "couch": ["소파"],
    "potted plant": ["화분", "식물", "관엽식물"],
    "bed": [
        "침대",
        # 병원 컨텍스트
        "병상", "환자침대", "베드",
    ],
    "dining table": ["식탁", "테이블", "탁자"],
    "toilet": ["변기"],
    "tv": ["텔레비전", "티비", "tv"],
    "laptop": ["노트북", "랩탑"],
    "mouse": ["마우스"],
    "remote": [
        "리모컨", "리모트",
        # 병원 컨텍스트
        "호출벨", "콜벨", "환자호출기",
    ],
    "keyboard": ["키보드"],
    "cell phone": ["스마트폰", "핸드폰", "전화기", "휴대폰", "폰"],
    "microwave": ["전자레인지", "마이크로웨이브"],
    "oven": ["오븐"],
    "toaster": ["토스터"],
    "sink": ["싱크대", "세면대"],
    "refrigerator": ["냉장고"],
    "book": [
        "책",
        # 병원 컨텍스트
        "차트", "환자차트", "의무기록", "기록지", "서류",
        "처방전", "처방", "진료기록",
    ],
    "clock": ["시계"],
    "vase": ["꽃병", "화병"],
    "scissors": [
        "가위",
        # 병원 컨텍스트
        "수술가위", "의료가위",
    ],
    "teddy bear": ["곰인형", "테디베어", "인형"],
    "hair drier": ["헤어드라이어", "드라이기"],
    "toothbrush": ["칫솔"],
}

# 길이 내림차순으로 정렬한 (정규화_별명, 클래스명) 리스트 — 더 긴 별명을 먼저 매칭하여
# "곰인형"이 "곰"보다 먼저 잡히게 함.
def _build_object_alias_lookup(aliases_dict):
    flat = []
    for cls_name, aliases in aliases_dict.items():
        for alias in aliases:
            t = alias.strip().replace(" ", "")
            t = re.sub(r"[^가-힣a-zA-Z0-9]", "", t)
            if t:
                flat.append((t, cls_name))
    flat.sort(key=lambda p: -len(p[0]))
    return flat


OBJECT_ALIAS_LIST = _build_object_alias_lookup(OBJECT_ALIASES)


# 마커 별명 룩업 — 긴 별명("1번 병실")이 짧은 것("1번")보다 먼저 매칭되도록 정렬.
def _build_marker_alias_lookup(aliases_dict):
    flat = []
    for marker_id, aliases in aliases_dict.items():
        for alias in aliases:
            t = alias.strip().replace(" ", "")
            t = re.sub(r"[^가-힣a-zA-Z0-9]", "", t)
            if t:
                flat.append((t, int(marker_id)))
    flat.sort(key=lambda p: -len(p[0]))
    return flat


MARKER_ALIAS_LIST = _build_marker_alias_lookup(MARKER_ALIASES)

# STT 안정화
VOLUME_MARGIN = 1800          # 소음 위에 더할 값 (클수록 둔감)
SILENCE_MARGIN_RATIO = float(os.environ.get("SILENCE_MARGIN_RATIO", "0.35"))  # 말 끝 판정 (낮을수록 빨리 종료)
MIN_SPEECH_PEAK = 2500        # 이보다 작으면 Whisper 호출 안 함
VOICE_COOLDOWN_SEC = float(os.environ.get("VOICE_COOLDOWN_SEC", "0.6" if STT_FAST else "1.2"))  # 같은 명령 연속 방지

# 말 시작 앞부분이 잘리는 문제 방지용
PRE_ROLL_SECONDS = float(os.environ.get("PRE_ROLL_SECONDS", "0.3" if STT_FAST else "0.45"))
PRE_ROLL_CHUNKS = max(1, int(RATE / CHUNK * PRE_ROLL_SECONDS))

# --- 카메라 캘리브레이션 ---
camera_matrix = np.array([
    [949.05329017,   0.0,         640.71382071],
    [  0.0,         947.84311519, 356.21657461],
    [  0.0,           0.0,           1.0       ]
], dtype=np.float32)
dist_coeffs = np.array([[
    2.82644050e-01, -1.96586009e+00, -2.82757465e-03,
    1.31412782e-03,  3.87257364e+00
]], dtype=np.float32)

MARKER_LENGTH = 0.12
AREA_IDS = [0, 1, 2, 3]   # 좌상부터 시계방향: 0=좌상, 1=우상, 2=우하, 3=좌하
ROBOT_ID = 4
PLACE_MARKER_IDS = [0, 1, 2, 3]
RELATIVE_MOVE_SHORT_CM = float(os.environ.get("RELATIVE_MOVE_SHORT_CM", "20.0"))
RELATIVE_MOVE_MEDIUM_CM = float(os.environ.get("RELATIVE_MOVE_MEDIUM_CM", "40.0"))
RELATIVE_MOVE_LONG_CM = float(os.environ.get("RELATIVE_MOVE_LONG_CM", "60.0"))

# --- 제어 파라미터 ---
# 도착 판정: 목표와 이 거리(cm) 이내면 도착·정지 (정밀 추격 대신 근처면 충분)
ARRIVAL_DIST = float(os.environ.get("ARRIVAL_DIST", "15.0"))
# 이 거리부터 속도를 줄여 마커 가림·미세 추격 완화
SLOWDOWN_DIST = float(os.environ.get("SLOWDOWN_DIST", "30.0"))
# 축별 데드존: 이보다 작은 오차는 0으로 처리
DEADZONE_CM = float(os.environ.get("DEADZONE_CM", "6.0"))
# 이 속도 미만이면 더 움직이지 않고 도착 처리
MIN_CMD_SPEED = float(os.environ.get("MIN_CMD_SPEED", "0.10"))
# 짧은 상대 이동(앞/뒤/좌/우 10/20/30cm) 전용 — ARRIVAL_DIST보다 작아야 함
RELATIVE_ARRIVAL_DIST = float(os.environ.get("RELATIVE_ARRIVAL_DIST", "5.0"))
RELATIVE_DEADZONE_CM = float(os.environ.get("RELATIVE_DEADZONE_CM", "2.5"))
RELATIVE_MIN_CMD_SPEED = float(os.environ.get("RELATIVE_MIN_CMD_SPEED", "0.06"))
# 위치 변화가 거의 없는 상태가 이 시간(s) 이상 지속되면 강제 도착 (정체 탈출)
STAGNATION_TIMEOUT = float(os.environ.get("STAGNATION_TIMEOUT", "1.5"))
# 0~3번: 마커 중심에서 이 거리 이내면 '근처 도착' (가림 방지)
MARKER_NEAR_RADIUS = float(os.environ.get("MARKER_NEAR_RADIUS", "40.0"))
# 마커 앞(로봇 쪽) 정지점 — 중심에서 이만큼 앞
MARKER_APPROACH_OFFSET = float(os.environ.get("MARKER_APPROACH_OFFSET", "35.0"))
MARKER_ARRIVAL_DIST = float(os.environ.get("MARKER_ARRIVAL_DIST", "25.0"))
MARKER_DEADZONE_CM = float(os.environ.get("MARKER_DEADZONE_CM", "10.0"))
MARKER_MIN_CMD_SPEED = float(os.environ.get("MARKER_MIN_CMD_SPEED", "0.06"))

# YOLO 물체로 이동할 때 — 마커보다 훨씬 가까이 접근 (마커는 정확한 평면 위치지만
# 물체는 bbox foot 투영이라 더 가까이 가도 안전. 픽업·관찰용도 고려해 짧게)
OBJECT_NEAR_RADIUS = float(os.environ.get("OBJECT_NEAR_RADIUS", "18.0"))
OBJECT_APPROACH_OFFSET = float(os.environ.get("OBJECT_APPROACH_OFFSET", "12.0"))
OBJECT_ARRIVAL_DIST = float(os.environ.get("OBJECT_ARRIVAL_DIST", "8.0"))
OBJECT_DEADZONE_CM = float(os.environ.get("OBJECT_DEADZONE_CM", "4.0"))
OBJECT_MIN_CMD_SPEED = float(os.environ.get("OBJECT_MIN_CMD_SPEED", "0.05"))

# 카메라 기울기 + 로봇 마커 높이 보정 (실험적, 기본 OFF).
# 로봇 마커는 로봇 위쪽(평균 12cm)에 있어 카메라가 기울면 바닥 투영 오차 발생.
# solvePnP가 불안정할 수 있어 기본 비활성. 카메라 천장 고정 시 ON 권장.
ROBOT_MARKER_HEIGHT_CM = float(os.environ.get("ROBOT_MARKER_HEIGHT_CM", "12.0"))
PARALLAX_CORRECTION = os.environ.get("PARALLAX_CORRECTION", "0") == "1"
# 보정 안전 한계: 추정 카메라 높이가 이보다 낮거나 보정 계수가 이 미만이면 보정 건너뜀
PARALLAX_MIN_CAM_HEIGHT_CM = float(os.environ.get("PARALLAX_MIN_CAM_HEIGHT_CM", "60.0"))
PARALLAX_MIN_FACTOR = float(os.environ.get("PARALLAX_MIN_FACTOR", "0.70"))
P_GAIN = 1.5
SPEED_SCALER = 0.015
MAX_VEL = 0.5
MOTOR_SEND_INTERVAL = 0.05  # 50ms마다 재전송 (로봇 watchdog 대응)

# --- 매니퓰레이터 (ESP-NOW, espnow-bridge 시리얼 M,<mac>,<baseAngle>,<cmdNumber> 형식) ---
# 수신측 struct: { int baseAngle; int cmdNumber; }
# cmdNumber: 51=내려, 52=집어, 53/54=기타 (펌웨어 정의에 따름)
MANIP_MAC = os.environ.get("MANIP_MAC", "30:76:f5:aa:2b:cc").strip().lower()
MANIP_BTN_W = 64
MANIP_BTN_H = 34
MANIP_BTN_MARGIN = 10
MANIP_BTN_GAP = 8
# baseAngle 서보 범위 (0~180, 90=정면). 좌우 어느 쪽이 어느 각도인지는 하드웨어 마운팅에 따름.
MANIP_BASE_ANGLE_INIT = int(os.environ.get("MANIP_BASE_ANGLE_INIT", "90"))
MANIP_BASE_ANGLE_MIN = int(os.environ.get("MANIP_BASE_ANGLE_MIN", "0"))
MANIP_BASE_ANGLE_MAX = int(os.environ.get("MANIP_BASE_ANGLE_MAX", "180"))
MANIP_ANGLE_STEP = int(os.environ.get("MANIP_ANGLE_STEP", "10"))
# 물체 위치 → 매니퓰 각도 부호. 자동집기 시 좌/우가 반대로 가면 부호 뒤집기.
MANIP_ANGLE_SIGN = int(os.environ.get("MANIP_ANGLE_SIGN", "-1"))
# 자동 집기 시퀀스 타이밍.
# 수신부 매니퓰레이터가 시나리오 51(내리기)을 끝낼 시간을 충분히 줘야 한다.
# 너무 짧으면 51이 끝나기 전에 52가 도착해 두 동작이 겹쳐 "동시에 온 것처럼" 보임.
# 매니퓰 동작이 더 느리다면 4.0초 이상으로 늘리세요.
AUTO_PICK_LOWER_DELAY = float(os.environ.get("AUTO_PICK_LOWER_DELAY", "3.5"))
AUTO_PICK_GRAB_DELAY = float(os.environ.get("AUTO_PICK_GRAB_DELAY", "2.5"))
# 매니퓰 버튼 정의 — (label, kind, value)
#   kind="cmd": value를 cmdNumber로 송신 (현재 baseAngle 같이 동봉)
#   kind="toggle": 51 ↔ 52 자동 번갈아 송신
#   kind="angle_inc"/"angle_dec": baseAngle만 ±MANIP_ANGLE_STEP
#   kind="angle_center": baseAngle을 MANIP_BASE_ANGLE_INIT(중앙)으로
# 아래에 가까울수록 화면 하단에 배치됨 (TOG가 최하단)
MANIP_BUTTONS = [
    ("TOG", "toggle", None),
    ("L<", "angle_dec", None),
    ("R>", "angle_inc", None),
    ("C|", "angle_center", None),
    ("53", "cmd", 53),
    ("54", "cmd", 54),
]
ALIGN_ANGLE_TOLERANCE = float(os.environ.get("ALIGN_ANGLE_TOLERANCE", "3.0"))
OMEGA_GAIN = float(os.environ.get("OMEGA_GAIN", "0.020"))
MAX_OMEGA = float(os.environ.get("MAX_OMEGA", "0.45"))
# 정지마찰 극복용 최소 회전 명령. 작은 omega는 모터가 무시.
ROTATE_MIN_OMEGA = float(os.environ.get("ROTATE_MIN_OMEGA", "0.18"))
OMEGA_SIGN = float(os.environ.get("OMEGA_SIGN", "1"))  # 회전 방향 반대면 -1
ROTATE_DEFAULT_DEG = float(os.environ.get("ROTATE_DEFAULT_DEG", "30"))
# 카메라 각도 보정: atan2 결과에 적용
ROBOT_ANGLE_OFFSET = float(os.environ.get("ROBOT_ANGLE_OFFSET", "0"))
ROBOT_ANGLE_SCALE = float(os.environ.get("ROBOT_ANGLE_SCALE", "1"))
# 로봇 ArUco 마커의 "윗변(c0~c1)"이 로봇의 어느 쪽을 가리키는가
#   "head" = 마커 윗변이 로봇 머리(진행 방향)를 향함 — 마커를 새 머리쪽으로
#            돌려 부착한 경우. "앞으로" 명령이 마커 윗변 방향으로 전진.
#   "tail" = 마커 윗변이 로봇 엉덩이를 향함 — 마커는 그대로 두고 위치만 뒤로
#            옮긴 경우. "앞으로" 명령이 마커 윗변 반대 방향으로 전진.
# 런타임에 'f' 키로 즉시 토글 가능 — 한 번 누르면 head ↔ tail.
ROBOT_MARKER_TOP = os.environ.get("ROBOT_MARKER_TOP", "head").strip().lower()
# 모터의 "앞쪽 휠 회전 방향"이 비전의 머리 방향과 반대일 때 켜기.
# 예: 마커는 새 머리쪽으로 뒤집었지만 메카넘 휠 배선·장착은 옛 머리 기준 그대로일 때.
# 켜지면 vx, vy를 반전해서 보냄 (omega는 회전축이 같으니 그대로).
# 런타임에 'r' 키로 토글 가능.
# 현재 셋업(마커는 새 머리쪽, 휠은 옛 머리 기준)에 맞춰 기본 ON.
MOTOR_DRIVE_INVERT = os.environ.get("MOTOR_DRIVE_INVERT", "1") == "1"
# 비전 각도 변화 → 실제 회전 각도 (과회전이면 0.7~0.8로 낮춤)
ROTATE_VISION_CALIB = float(os.environ.get("ROTATE_VISION_CALIB", "0.72"))
# 제자리 회전: 시작 위치 고정 + 미세 위치 보정 (과하면 오히려 밀림)
ROTATE_HOLD_GAIN = float(os.environ.get("ROTATE_HOLD_GAIN", "0.6"))
ROTATE_MAX_VEL = float(os.environ.get("ROTATE_MAX_VEL", "0.10"))
ROTATE_POS_TOLERANCE_CM = float(os.environ.get("ROTATE_POS_TOLERANCE_CM", "2.5"))

# --- 공유 상태 ---
state_lock = threading.Lock()
target_pos = None
target_planned_dist = None  # 상대 이동 시 계획 거리(cm) — 짧은 이동은 별도 도착 기준
target_heading_deg = None   # 화면 표시용 목표 방향(도)
rotate_anchor_pos = None    # 회전 시작 시 (x,y) 고정 — 제자리 회전용
# ("delta", 시작각, 목표회전각) | ("align", 목표절대각) — align=마커0→1 정면
rotate_task = None
# 로봇 기준 이동: (전진cm, 좌측cm, 시작x, 시작y, 시작각도) — 명령 시 방향 고정
body_move_target = None
current_H = None
robot_pos = None          # (rx, ry, angle_deg)
marker_world = {}         # marker_id -> np.array([x, y])
go_marker_id = None       # 0~3번 음성 이동 시 목표 마커 (근처 도착 모드)
detected_objects = []     # YOLO 검출 결과: list of dict {cls, bbox, world, conf}
target_object_class = None  # 이 클래스는 장애물 취급 안 함 (자기 자신 회피 방지)
yolo_busy = False         # YOLO 추론 비동기 실행 중 표시
yolo_input_queue = queue.Queue(maxsize=1)  # 메인 → YOLO 워커 프레임 큐 (최신 1개만 유지)
voice_status = "STT 대기 중"
voice_cmd_queue = queue.Queue()
mic_lock = threading.Lock()
stop_event = threading.Event()
stt_paused = False
mic_muted_by_user = False
last_voice_cmd_time = 0.0
mic_level = 0.0
mic_threshold_display = 0.0
ui_frame_wh = (640, 480)
manip_status = ""
manip_flash_cmd = None
manip_flash_until = 0.0
# 매니퓰레이터 런타임 상태
manip_base_angle = MANIP_BASE_ANGLE_INIT  # 현재 baseAngle (서보 0~180)
manip_toggle_state = 51         # TOG 버튼이 다음에 보낼 cmdNumber (51 ↔ 52)
# 자동 집기 시퀀스 (도착 후 51→대기→52)
auto_pick_pending_class = None  # 도착하면 이 클래스를 자동 집기
auto_pick_phase = "idle"        # "idle" | "lowering" | "grabbing"
auto_pick_phase_start = 0.0
auto_pick_target_angle = 90
# 단발 매니퓰 명령 ("잡아줘"=51 / "내려놔줘"=52 등) — 메인 루프가 다음 iter에 송신 후 None으로 리셋
manip_raw_pending = None

# --- ArUco ---
dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
parameters = aruco.DetectorParameters()
detector = aruco.ArucoDetector(dictionary, parameters)


def normalize_text(text: str) -> str:
    t = text.strip().replace(" ", "")
    return re.sub(r"[^가-힣a-zA-Z0-9]", "", t)


def is_whisper_hallucination(text: str) -> bool:
    """조용할 때 Whisper가 같은 문장을 반복하는 환각 필터."""
    chunks = [c.strip() for c in re.split(r"[.。\s]+", text) if c.strip()]
    if len(chunks) >= 2 and len(set(normalize_text(c) for c in chunks)) == 1:
        return True
    t = normalize_text(text)
    if t.count("번장소") >= 2 or t.count("번으로") >= 2:
        return True
    if len(t) > 15 and len(chunks) >= 3:
        return True
    return False


def speech_peak(audio_np: np.ndarray) -> float:
    return float(np.max(np.abs(audio_np.astype(np.float32))))


def prepare_audio_for_stt(audio_np: np.ndarray) -> np.ndarray:
    audio = audio_np.astype(np.float32) / 32768.0
    peak = float(np.max(np.abs(audio)))
    if peak > 1e-5:
        audio = audio * (0.95 / peak)
    return audio


def trim_speech_audio(audio_np: np.ndarray, frame: int = 512, thresh_ratio: float = 0.025) -> np.ndarray:
    """Whisper에 넣기 전 앞뒤 무음을 잘라 변환 시간을 줄임."""
    if len(audio_np) <= frame:
        return audio_np
    f = audio_np.astype(np.float32)
    n_frames = max(1, len(f) // frame)
    peaks = np.array([
        float(np.max(np.abs(f[i * frame:(i + 1) * frame])))
        for i in range(n_frames)
    ])
    threshold = float(np.max(peaks)) * thresh_ratio
    voiced = peaks > threshold
    if not np.any(voiced):
        return audio_np
    start_f = int(np.argmax(voiced))
    end_f = n_frames - int(np.argmax(voiced[::-1]))
    start = start_f * frame
    end = min(len(audio_np), end_f * frame + frame)
    if end - start < frame:
        return audio_np
    return audio_np[start:end]


def cap_audio_for_stt(audio_np: np.ndarray) -> np.ndarray:
    """Whisper 컨텍스트 한도를 넘지 않도록 최근 N초만 사용."""
    max_samples = int(RATE * STT_MAX_AUDIO_SECONDS)
    if len(audio_np) > max_samples:
        return audio_np[-max_samples:]
    return audio_np


def normalize_marker_numbers(text: str) -> str:
    """Whisper 한글 숫자/발음 변형을 0~3번 숫자 표기로 통일."""
    t = text
    replacements = [
        ("삼번", "3번"), ("세번", "3번"), ("쓰리번", "3번"),
        ("이번", "2번"), ("두번", "2번"),
        ("일번", "1번"), ("한번", "1번"),
        ("영번", "0번"), ("공번", "0번"), ("제로번", "0번"),
    ]
    for src, dst in replacements:
        t = t.replace(src, dst)
    return t


def normalize_angle_deg(angle: float) -> float:
    a = float(angle) % 360.0
    if a > 180.0:
        a -= 360.0
    return a


def angle_error_deg(current: float, target: float) -> float:
    return normalize_angle_deg(target - current)


def signed_angle_delta_deg(current: float, start: float) -> float:
    return normalize_angle_deg(current - start)


def compute_robot_angle_deg(f_real, r_real) -> float:
    """로봇 마커 앞·뒤 중점 벡터 → 각도(도) + 카메라 보정."""
    raw = math.degrees(math.atan2(
        f_real[1] - r_real[1], f_real[0] - r_real[0]
    ))
    return ROBOT_ANGLE_OFFSET + ROBOT_ANGLE_SCALE * raw


def field_heading_markers_01(marker_world_dict) -> float | None:
    """마커 0→1 방향(정면) 각도 — ArUco 필드 상단 가로축."""
    if 0 not in marker_world_dict or 1 not in marker_world_dict:
        return None
    p0 = marker_world_dict[0]
    p1 = marker_world_dict[1]
    return math.degrees(math.atan2(float(p1[1] - p0[1]), float(p1[0] - p0[0])))


def world_to_robot_vel(vwx: float, vwy: float, robot_angle_deg: float):
    """월드(cm/s 스케일) 속도를 메카넘 vx, vy 명령으로 변환."""
    theta_rad = math.radians(-robot_angle_deg)
    vx = vwx * math.cos(theta_rad) - vwy * math.sin(theta_rad)
    vy = vwx * math.sin(theta_rad) + vwy * math.cos(theta_rad)
    return vx, -vy


def robot_frame_offset_to_world(forward_cm: float, left_cm: float, angle_deg: float):
    """로봇 기준 전진·좌측(cm)을 월드 좌표 오프셋으로 변환."""
    rad = math.radians(angle_deg)
    fwd_x, fwd_y = math.cos(rad), math.sin(rad)
    left_x, left_y = math.sin(rad), -math.cos(rad)
    return (
        forward_cm * fwd_x + left_cm * left_x,
        forward_cm * fwd_y + left_cm * left_y,
    )


def body_move_progress(rx: float, ry: float, start_rx: float, start_ry: float, start_angle_deg: float):
    """명령 시 로봇 좌표계 기준으로 얼마나 이동했는지(cm)."""
    dx, dy = rx - start_rx, ry - start_ry
    rad = math.radians(start_angle_deg)
    traveled_fwd = dx * math.cos(rad) + dy * math.sin(rad)
    traveled_left = dx * math.sin(rad) - dy * math.cos(rad)
    return traveled_fwd, traveled_left


def clear_motion_targets(voice_label: str = "정지"):
    global target_pos, target_planned_dist, target_heading_deg, rotate_anchor_pos, body_move_target
    global rotate_task, go_marker_id, target_object_class, voice_status
    global auto_pick_pending_class
    with state_lock:
        target_pos = None
        target_planned_dist = None
        target_heading_deg = None
        rotate_anchor_pos = None
        body_move_target = None
        rotate_task = None
        go_marker_id = None
        target_object_class = None
        auto_pick_pending_class = None
        voice_status = voice_label


def start_rotate_task(task, label: str):
    """회전 시작 — task: ('delta', start°, Δ°) 또는 ('align', 목표°)."""
    global target_pos, voice_status, target_planned_dist, target_heading_deg, rotate_anchor_pos
    global body_move_target, rotate_task
    with state_lock:
        if robot_pos is None:
            print(f"[VOICE] {label} 실패: 로봇 마커 미검출")
            return False
        rx, ry, angle_deg = robot_pos
        target_pos = None
        target_planned_dist = None
        body_move_target = None
        rotate_task = task
        rotate_anchor_pos = (float(rx), float(ry))
        if task[0] == "delta":
            target_heading_deg = None
        else:
            target_heading_deg = float(task[1])
        voice_status = label
    if task[0] == "delta":
        print(
            f"[VOICE] {label} -> 시작 {task[1]:.1f}° / 목표 Δ{task[2]:+.0f}° "
            f"(비전보정×{ROTATE_VISION_CALIB})"
        )
    else:
        print(f"[VOICE] {label} -> 마커0→1 방향 {task[1]:.1f}° (앵커 {rx:.1f},{ry:.1f}cm)")
    return True


def start_robot_body_move(forward_cm: float, left_cm: float, label: str):
    """로봇 현재 방향 기준 전진·좌측 이동 (ArUco 필드 축과 무관)."""
    global target_pos, voice_status, target_planned_dist, target_heading_deg, rotate_anchor_pos, body_move_target
    with state_lock:
        if robot_pos is None:
            print(f"[VOICE] {label} 실패: 로봇 마커 미검출")
            return False
        rx, ry, angle_deg = robot_pos
        target_pos = None
        target_planned_dist = math.hypot(forward_cm, left_cm)
        target_heading_deg = None
        rotate_anchor_pos = None
        body_move_target = (
            float(forward_cm), float(left_cm),
            float(rx), float(ry), float(angle_deg),
        )
        voice_status = label
    ox, oy = robot_frame_offset_to_world(forward_cm, left_cm, angle_deg)
    print(
        f"[VOICE] {label} -> 로봇 기준 전진{forward_cm:+.0f} 좌{left_cm:+.0f}cm "
        f"(방향{angle_deg:.0f}°, 목표약({rx + ox:.0f},{ry + oy:.0f}))"
    )
    return True


def parse_align_forward_command(t: str):
    """정면/앞을 봐 → ArUco 필드 기준 방향 정렬."""
    align_keywords = (
        "정면봐", "정면으로", "정면보", "정면", "앞을봐", "앞을보",
        "방향맞춰", "방향맞추", "정렬해", "똑바로", "바라봐",
    )
    if any(k in t for k in align_keywords):
        return ("ALIGN_FORWARD",)
    return None


def parse_rotate_angle_deg(t: str) -> float:
    """회전 각도: '한바퀴=360', '두바퀴=720', '45도' 등. 숫자 없으면 기본 30도."""
    # 바퀴 수 우선 (한바퀴, 두바퀴, 세바퀴, 1바퀴 등) — 360°는 위쪽에서 처리
    revolution_words = {
        "한바퀴": 360, "1바퀴": 360, "한 바퀴": 360,
        "두바퀴": 720, "2바퀴": 720, "두 바퀴": 720,
        "세바퀴": 1080, "3바퀴": 1080, "세 바퀴": 1080,
        "네바퀴": 1440, "4바퀴": 1440,
    }
    for word, deg in revolution_words.items():
        if word.replace(" ", "") in t:
            return float(deg)

    m = re.search(r"(\d{1,4})\s*도", t)
    if m:
        return float(min(1440, max(1, int(m.group(1)))))
    m = re.search(r"(\d{1,4})(?=회전|돌)", t)
    if m:
        return float(min(1440, max(1, int(m.group(1)))))

    korean_angle_words = [
        ("삼백육십", 360),
        ("백팔십", 180), ("백구십", 90), ("구십", 90), ("팔십", 80),
        ("칠십", 70), ("육십", 60), ("오십", 50), ("사십", 45),
        ("삼십", 30), ("이십", 20), ("십오", 15), ("십", 10),
        ("사오", 45), ("삼오", 35),
    ]
    for word, deg in korean_angle_words:
        if word in t:
            return float(deg)
    return ROTATE_DEFAULT_DEG


def parse_rotate_command(t: str):
    """왼쪽/오른쪽 회전 — 기본 30°, 'N도' 말하면 해당 각도.
    한바퀴/360°/720° 등 풀 회전 명령은 방향 미지정 허용 → AUTO."""
    has_revolution = any(
        k in t for k in ("한바퀴", "1바퀴", "한 바퀴", "두바퀴", "2바퀴", "세바퀴", "3바퀴", "네바퀴", "4바퀴")
    )
    if not has_revolution and not any(
        k in t for k in ("회전", "돌아", "돌려", "돌리", "턴", "회전해", "돌려줘")
    ):
        return None

    deg = parse_rotate_angle_deg(t)
    has_left = "왼쪽" in t or "좌회전" in t or "좌로" in t
    has_right = "오른쪽" in t or "우회전" in t or "우로" in t

    if has_left and not has_right:
        return ("ROTATE_LEFT", deg)
    if has_right and not has_left:
        return ("ROTATE_RIGHT", deg)
    # 방향 미지정 — 큰 각도(≥180)는 풀회전 자동, 작은 각도는 무시(기존 동작)
    if deg >= 180:
        return ("ROTATE_AUTO", deg)
    return None


def parse_move_distance_cm(t: str) -> float:
    """조금만=10cm, 기본=20cm, 많이=30cm."""
    if any(k in t for k in ("많이", "크게", "길게", "멀리", "쭉")):
        return RELATIVE_MOVE_LONG_CM
    if any(k in t for k in ("조금", "조금만", "살짝", "약간", "살짝만")):
        return RELATIVE_MOVE_SHORT_CM
    return RELATIVE_MOVE_MEDIUM_CM


def directional_result(cmd: str, t: str):
    return (cmd, parse_move_distance_cm(t))


def parse_directional_command(t: str):
    """전·후 + 좌·우 조합을 문자열에서 직접 해석 (대각선 키워드 혼동 방지)."""
    move_cm = parse_move_distance_cm(t)
    has_left = "왼쪽" in t
    has_right = "오른쪽" in t
    has_front = "앞으로" in t or "전진" in t or ("앞" in t and "뒤" not in t)
    has_back = "뒤로" in t or "후진" in t or ("뒤" in t and "앞" not in t)

    if has_front and has_left and not has_right:
        return ("FRONT_LEFT", move_cm)
    if has_front and has_right and not has_left:
        return ("FRONT_RIGHT", move_cm)
    if has_back and has_left and not has_right:
        return ("BACK_LEFT", move_cm)
    if has_back and has_right and not has_left:
        return ("BACK_RIGHT", move_cm)
    if has_front and not has_left and not has_right:
        return ("FORWARD", move_cm)
    if has_back and not has_left and not has_right:
        return ("BACKWARD", move_cm)
    if has_left and not has_front and not has_back:
        return ("LEFT", move_cm)
    if has_right and not has_front and not has_back:
        return ("RIGHT", move_cm)
    return None


def parse_voice_command(text: str):
    t = normalize_marker_numbers(normalize_text(text))
    if not t:
        return None

    # 마커 별명 — 긴 별명을 먼저 시도 ("1번 병실"이 "1번"보다 우선).
    # 정규식 ([0-3])번 매칭은 별명 매칭 실패 후로 미룸.
    for alias_norm, marker_id in MARKER_ALIAS_LIST:
        if alias_norm in t:
            return ("GO_MARKER", int(marker_id))

    place_match = re.search(r"([0-3])번", t)
    if place_match:
        return ("GO_MARKER", int(place_match.group(1)))

    # YOLO 검출 클래스로 이동: "사람한테 가", "곰인형으로 가" 등
    # 긴 별명이 먼저 매칭되어 "곰인형"이 "곰"보다 우선.
    # 픽업 키워드는 STT 흔한 오인식까지 포함해서 폭넓게 인정 ("집어"가 짧아 오인 잦음).
    pick_keywords = (
        # 표준
        "집어", "집어줘", "집어요", "집어라", "집기",
        "잡아", "잡아줘", "잡아라", "잡어",
        "픽업", "픽업해",
        "들어", "들어줘", "들어올려", "들어올려줘",
        "주워", "주워줘", "줍어",
        "쥐어", "쥐어줘",
        # Whisper 흔한 오인식 (집어 → 지퍼/지버/찝어/지펴/지바 등)
        "지퍼", "지퍼줘", "지퍼라",
        "지버", "지버줘",
        "지펴", "지펴줘",
        "찝어", "찝어줘",
        "지바",
    )
    is_pick = any(k in t for k in pick_keywords)
    for alias_norm, cls_name in OBJECT_ALIAS_LIST:
        if alias_norm in t:
            if is_pick:
                return ("PICK_OBJECT", cls_name)
            return ("GO_OBJECT", cls_name)

    # 단발 매니퓰 명령 — 객체 별명이 없을 때만 매칭.
    # "내려놔/놔줘/놓아"가 "잡아"보다 먼저 — 둘 다 들어있으면 내려놓기를 우선.
    drop_keywords = (
        "내려놔", "내려놔줘", "내려놔라", "내려놓", "내려놓아", "내려놓아줘",
        "놔줘", "놔라", "놓아", "놓아줘", "놓아라", "놓아둬",
    )
    if any(k in t for k in drop_keywords):
        return ("MANIP_RAW", 52)

    grab_keywords = (
        "잡아줘", "잡아라", "잡어줘",
        # Whisper 오인식 변형
        "자바줘", "잠아줘",
    )
    if any(k in t for k in grab_keywords):
        return ("MANIP_RAW", 51)

    # 객체 지정 없이 단독 "집어/픽업/들어" → 매니퓰만 51→52 실행 (시퀀스 테스트용)
    if is_pick:
        return ("PICK_NOW",)

    align_cmd = parse_align_forward_command(t)
    if align_cmd is not None:
        return align_cmd

    rotate_cmd = parse_rotate_command(t)
    if rotate_cmd is not None:
        return rotate_cmd

    directional = parse_directional_command(t)
    if directional is not None:
        return directional

    rules = [
        ("STOP", ["멈춰", "멈춰라", "멈추세요", "정지", "스톱", "멈춤", "스탑"]),
        ("ALIGN_FORWARD", ["정면봐", "정면으로", "정면보기", "정면", "앞을봐", "앞을보기", "방향맞춰"]),
        ("ROTATE_LEFT", ["왼쪽으로회전", "왼쪽회전", "좌회전", "왼쪽으로돌아", "왼쪽으로돌려"]),
        ("ROTATE_RIGHT", ["오른쪽으로회전", "오른쪽회전", "우회전", "오른쪽으로돌아", "오른쪽으로돌려"]),
        ("FRONT_LEFT", ["왼쪽앞으로가", "왼쪽앞으로", "앞왼쪽으로", "앞왼쪽", "왼쪽전방"]),
        ("FRONT_RIGHT", ["오른쪽앞으로가", "오른쪽앞으로", "앞오른쪽으로", "앞오른쪽", "오른쪽전방"]),
        ("BACK_LEFT", ["왼쪽뒤로가", "왼쪽뒤로", "뒤왼쪽으로", "뒤왼쪽"]),
        ("BACK_RIGHT", ["오른쪽뒤로가", "오른쪽뒤로", "뒤오른쪽으로", "뒤오른쪽"]),
        ("FORWARD", ["앞으로가", "앞으로간다", "앞으로", "전진"]),
        ("BACKWARD", ["뒤로가", "뒤로간다", "뒤로", "후진"]),
        ("LEFT", ["왼쪽으로가", "왼쪽으로", "왼쪽"]),
        ("RIGHT", ["오른쪽으로가", "오른쪽으로", "오른쪽"]),
    ]

    for cmd, keywords in rules:
        for keyword in sorted(keywords, key=len, reverse=True):
            if keyword in t:
                if cmd in RELATIVE_MOVE_COMMANDS:
                    return directional_result(cmd, t)
                if cmd in ("ROTATE_LEFT", "ROTATE_RIGHT"):
                    return (cmd, parse_rotate_angle_deg(t))
                return (cmd,)

    best_cmd = None
    best_score = 0.0
    for cmd, keywords in rules:
        for keyword in keywords:
            score = difflib.SequenceMatcher(None, t, keyword).ratio()
            if score > best_score:
                best_score = score
                best_cmd = cmd

    if best_score >= 0.55:
        if best_cmd in RELATIVE_MOVE_COMMANDS:
            return directional_result(best_cmd, t)
        if best_cmd in ("ROTATE_LEFT", "ROTATE_RIGHT"):
            return (best_cmd, parse_rotate_angle_deg(t))
        return (best_cmd,)
    return None


def approach_stop_point(target_pos, robot_pos_snapshot, near_radius, approach_offset, arrival_dist):
    """대상 중심에서 approach_offset만큼 앞(로봇 쪽)인 정지점 계산.
    이미 near_radius/오프셋+도착거리 이내면 현 위치를 그대로 반환해 정밀 추격 회피."""
    mx, my = float(target_pos[0]), float(target_pos[1])
    if robot_pos_snapshot is None:
        return np.array([mx, my], dtype=np.float32)
    rx, ry, _ = robot_pos_snapshot
    dx, dy = mx - rx, my - ry
    dist = math.hypot(dx, dy)
    if dist <= near_radius:
        return np.array([rx, ry], dtype=np.float32)
    if dist <= approach_offset + arrival_dist:
        return np.array([rx, ry], dtype=np.float32)
    inv = 1.0 / dist
    ux, uy = dx * inv, dy * inv
    return np.array(
        [mx - ux * approach_offset, my - uy * approach_offset],
        dtype=np.float32,
    )


def marker_approach_target(marker_pos, robot_pos_snapshot):
    """마커용 정지점 — MARKER_* 파라미터 사용."""
    return approach_stop_point(
        marker_pos, robot_pos_snapshot,
        MARKER_NEAR_RADIUS, MARKER_APPROACH_OFFSET, MARKER_ARRIVAL_DIST,
    )


def object_approach_target(obj_pos, robot_pos_snapshot):
    """YOLO 물체용 정지점 — OBJECT_* 파라미터(더 가까이) 사용."""
    return approach_stop_point(
        obj_pos, robot_pos_snapshot,
        OBJECT_NEAR_RADIUS, OBJECT_APPROACH_OFFSET, OBJECT_ARRIVAL_DIST,
    )


def compute_pick_base_angle(target_world, robot_pos_snapshot):
    """월드 물체 위치 → 매니퓰레이터 base 서보 각도(0~180).
    로봇 기준 상대 방향을 서보 각도로 매핑. 좌우가 반대로 가면 MANIP_ANGLE_SIGN 뒤집기."""
    if robot_pos_snapshot is None or target_world is None:
        return MANIP_BASE_ANGLE_INIT
    rx, ry, robot_angle = robot_pos_snapshot
    dx, dy = float(target_world[0]) - rx, float(target_world[1]) - ry
    if math.hypot(dx, dy) < 1e-3:
        return MANIP_BASE_ANGLE_INIT
    target_world_angle = math.degrees(math.atan2(dy, dx))
    relative = normalize_angle_deg(target_world_angle - robot_angle)
    servo = MANIP_BASE_ANGLE_INIT + relative * MANIP_ANGLE_SIGN
    return int(max(MANIP_BASE_ANGLE_MIN, min(MANIP_BASE_ANGLE_MAX, servo)))


def target_control_params(planned_dist, marker_id=None, object_class=None):
    """짧은 상대 이동 / 마커·물체 근처 도착 / 일반 이동별 도착·감속 기준."""
    if object_class is not None:
        return {
            "arrival_dist": OBJECT_ARRIVAL_DIST,
            "deadzone_cm": OBJECT_DEADZONE_CM,
            "min_cmd_speed": OBJECT_MIN_CMD_SPEED,
            "slowdown_dist": max(OBJECT_NEAR_RADIUS * 1.5, 20.0),
        }
    if marker_id is not None:
        return {
            "arrival_dist": MARKER_ARRIVAL_DIST,
            "deadzone_cm": MARKER_DEADZONE_CM,
            "min_cmd_speed": MARKER_MIN_CMD_SPEED,
            "slowdown_dist": max(MARKER_NEAR_RADIUS, 25.0),
        }
    if planned_dist is not None and planned_dist <= RELATIVE_MOVE_LONG_CM * 1.2:
        # 도착 반경: 명령거리의 25% (최소 2cm, 최대 RELATIVE_ARRIVAL_DIST).
        #   - 10cm 명령 → 2.5cm  (실제 ~7.5cm 진행)
        #   - 20cm 명령 → 5.0cm  (실제 ~15cm)
        #   - 30cm 명령 → 6.0cm 또는 RELATIVE_ARRIVAL_DIST 한계
        arrival = max(2.0, min(RELATIVE_ARRIVAL_DIST, planned_dist * 0.25))
        return {
            "arrival_dist": arrival,
            "deadzone_cm": RELATIVE_DEADZONE_CM,
            "min_cmd_speed": RELATIVE_MIN_CMD_SPEED,
            "slowdown_dist": max(planned_dist * 1.5, 10.0),
        }
    return {
        "arrival_dist": ARRIVAL_DIST,
        "deadzone_cm": DEADZONE_CM,
        "min_cmd_speed": MIN_CMD_SPEED,
        "slowdown_dist": SLOWDOWN_DIST,
    }


def set_target(pos, label: str, planned_dist=None):
    """월드(ArUco) 좌표 목표 — 클릭·N번 마커 이동용."""
    global target_pos, voice_status, target_planned_dist, target_heading_deg, rotate_anchor_pos, body_move_target
    with state_lock:
        target_pos = np.array([float(pos[0]), float(pos[1])], dtype=np.float32)
        target_planned_dist = planned_dist
        target_heading_deg = None
        rotate_anchor_pos = None
        body_move_target = None
        voice_status = label
    print(f"[VOICE] {label} -> X={pos[0]:.1f}cm, Y={pos[1]:.1f}cm")


def start_heading_align(label: str = "정면 정렬 (0→1)"):
    with state_lock:
        heading = field_heading_markers_01(marker_world)
    if heading is None:
        print(f"[VOICE] {label} 실패: 마커 0·1 미검출")
        return False
    return start_rotate_task(("align", heading), label)


def start_relative_rotation(delta_deg: float, label: str):
    """현재 각도에서 delta_deg만큼 회전 (왼쪽=+, 오른쪽=-).
    delta_deg는 360° 이상도 허용 (누적 회전각으로 판정)."""
    with state_lock:
        if robot_pos is None:
            print(f"[VOICE] {label} 실패: 로봇 마커 미검출")
            return False
        _, _, angle_deg = robot_pos
    return start_rotate_task(("delta", float(angle_deg), float(delta_deg)), label)


def pick_rotation_direction() -> int:
    """장애물이 적은 회전 방향 선택. 기본은 왼쪽(+1).
    로봇 좌측에 장애물이 더 많으면 오른쪽(-1) 반환."""
    with state_lock:
        if robot_pos is None:
            return 1
        rx, ry, angle = robot_pos
        objects = list(detected_objects)
    if not objects:
        return 1

    rad = math.radians(angle)
    fx, fy = math.cos(rad), math.sin(rad)
    lx, ly = math.sin(rad), -math.cos(rad)  # 좌(왼쪽) 단위벡터

    left_score = 0.0
    right_score = 0.0
    for obj in objects:
        w = obj.get("world")
        if w is None:
            continue
        dx, dy = w[0] - rx, w[1] - ry
        dist = math.hypot(dx, dy)
        if dist < 1e-3 or dist > 150.0:  # 1.5m 밖은 무시
            continue
        side = dx * lx + dy * ly  # +면 좌측, -면 우측
        weight = 1.0 / max(dist, 20.0)
        if side > 0:
            left_score += weight
        else:
            right_score += weight

    if left_score > right_score * 1.2:
        return -1  # 왼쪽이 막혀 있으니 오른쪽으로
    if right_score > left_score * 1.2:
        return 1   # 오른쪽이 막혀 있으니 왼쪽으로
    return 1       # 비슷하면 기본 왼쪽


def clear_target(label: str = "정지"):
    clear_motion_targets(label)
    print(f"[VOICE] {label}")


def relative_target_from_robot_axes(
    fwd_weight: float, left_weight: float, label: str, move_cm: float = RELATIVE_MOVE_MEDIUM_CM,
):
    """로봇 기준 전후·좌우 조합으로 move_cm만큼 이동 (대각선도 같은 거리)."""
    dist_w = math.hypot(fwd_weight, left_weight)
    if dist_w < 1e-6:
        return
    scale = move_cm / dist_w
    start_robot_body_move(fwd_weight * scale, left_weight * scale, label)


# (전후, 좌우) 가중치 — 로봇 좌표계 기준
RELATIVE_MOVE_COMMANDS = {
    "FORWARD": (1.0, 0.0, "앞으로"),
    "BACKWARD": (-1.0, 0.0, "뒤로"),
    "LEFT": (0.0, 1.0, "왼쪽"),
    "RIGHT": (0.0, -1.0, "오른쪽"),
    "FRONT_LEFT": (1.0, 1.0, "왼쪽 앞"),
    "FRONT_RIGHT": (1.0, -1.0, "오른쪽 앞"),
    "BACK_LEFT": (-1.0, 1.0, "왼쪽 뒤"),
    "BACK_RIGHT": (-1.0, -1.0, "오른쪽 뒤"),
}


def handle_voice_command(parsed):
    global last_voice_cmd_time, voice_status, go_marker_id, target_object_class

    if parsed is None:
        return

    now = time.time()
    if now - last_voice_cmd_time < VOICE_COOLDOWN_SEC:
        print(f"[STT] 쿨다운 중 ({VOICE_COOLDOWN_SEC}s) — 무시")
        return
    last_voice_cmd_time = now

    cmd = parsed[0]

    if cmd == "GO_MARKER":
        marker_id = parsed[1]
        nice_name = MARKER_PRIMARY_NAMES.get(marker_id, f"{marker_id}번")
        with state_lock:
            pos = marker_world.get(marker_id)
            rp = robot_pos
        if pos is None:
            print(f"[VOICE] {nice_name}({marker_id}번) 마커 미검출 — 마커가 보일 때 다시 말해주세요.")
            return
        approach = marker_approach_target(pos, rp)
        mx, my = float(pos[0]), float(pos[1])
        planned = math.hypot(mx - approach[0], my - approach[1])
        with state_lock:
            go_marker_id = marker_id
            target_object_class = None
        set_target(approach, f"{nice_name}({marker_id}번) 근처", planned_dist=planned)
        print(f"[VOICE] {nice_name}({marker_id}번) 근처 이동 (도착≤{MARKER_NEAR_RADIUS:.0f}cm)")
        return

    if cmd == "GO_OBJECT":
        cls_name = parsed[1]
        with state_lock:
            candidates = [o for o in detected_objects if o["cls"] == cls_name]
            rp = robot_pos
        if not candidates:
            print(f"[VOICE] '{cls_name}' 미검출 — 카메라에 보이게 해주세요.")
            return
        if rp is not None:
            rx, ry, _ = rp
            candidates.sort(key=lambda o: math.hypot(o["world"][0] - rx, o["world"][1] - ry))
        target_world = np.array(candidates[0]["world"], dtype=np.float32)
        approach = object_approach_target(target_world, rp)
        planned = math.hypot(
            target_world[0] - approach[0], target_world[1] - approach[1]
        )
        with state_lock:
            go_marker_id = None
            target_object_class = cls_name
        set_target(approach, f"{cls_name} 근처", planned_dist=planned)
        print(f"[VOICE] '{cls_name}' 근처 이동 (도착≤{OBJECT_NEAR_RADIUS:.0f}cm)")
        return

    if cmd == "PICK_OBJECT":
        # 이동하지 않음 — 필요하면 제자리 회전으로 물체를 향한 뒤 집기 시퀀스 실행
        global auto_pick_pending_class, auto_pick_phase
        global target_pos, target_planned_dist, body_move_target
        cls_name = parsed[1]
        if auto_pick_phase != "idle":
            print(f"[VOICE] 자동 집기 진행 중({auto_pick_phase}) — '{cls_name}' 무시")
            return
        with state_lock:
            candidates = [
                o for o in detected_objects
                if o["cls"] == cls_name and o["world"] is not None
            ]
            rp = robot_pos
        if not candidates:
            print(f"[VOICE] '{cls_name}' 미검출 — 카메라에 보이게 해주세요.")
            return
        if rp is None:
            print(f"[VOICE] '{cls_name}' 집기 실패: 로봇 마커 미검출")
            return

        rx, ry, robot_angle = rp
        candidates.sort(key=lambda o: math.hypot(o["world"][0] - rx, o["world"][1] - ry))
        obj_world = candidates[0]["world"]
        dx, dy = obj_world[0] - rx, obj_world[1] - ry
        dist_to_obj = math.hypot(dx, dy)
        target_world_angle = math.degrees(math.atan2(dy, dx))
        err = angle_error_deg(robot_angle, target_world_angle)

        if dist_to_obj > 60.0:
            print(
                f"[VOICE] 경고: '{cls_name}' {dist_to_obj:.0f}cm 떨어짐 — "
                f"매니퓰 닿을 거리에서 시도해주세요"
            )

        # 진행 중인 이동 명령만 정리 (auto_pick 상태는 살림)
        with state_lock:
            target_pos = None
            target_planned_dist = None
            body_move_target = None
            go_marker_id = None
            target_object_class = None

        if abs(err) > ALIGN_ANGLE_TOLERANCE:
            with state_lock:
                auto_pick_pending_class = cls_name
                voice_status = f"{cls_name} 향해 정렬 후 집기"
            start_rotate_task(
                ("align", target_world_angle),
                f"{cls_name} 정렬 후 집기",
            )
            print(f"[VOICE] '{cls_name}' 집기 — 먼저 {err:+.0f}° 회전")
        else:
            with state_lock:
                auto_pick_pending_class = cls_name
                auto_pick_phase = "ready"
                voice_status = f"{cls_name} 집기 시작"
            print(f"[VOICE] '{cls_name}' 정면 정렬됨({err:+.1f}°) — 바로 집기")
        return

    if cmd == "MANIP_RAW":
        # 단발 매니퓰 명령 — "잡아줘"(51) / "내려놔줘"(52) 등 1회 송신.
        global manip_raw_pending
        if auto_pick_phase != "idle":
            print(f"[VOICE] 자동 집기 진행 중({auto_pick_phase}) — 단발 명령 무시")
            return
        cmd_id = int(parsed[1])
        with state_lock:
            manip_raw_pending = cmd_id
            label = {51: "잡아", 52: "내려놔"}.get(cmd_id, f"cmd={cmd_id}")
            voice_status = f"매니퓰 단발: {label}({cmd_id})"
        print(f"[VOICE] 단발 매니퓰 명령 — (angle={MANIP_BASE_ANGLE_INIT}, cmd={cmd_id})")
        return

    if cmd == "PICK_NOW":
        # 대상/회전 없이 매니퓰레이터만 51(내려) → 52(집어) 즉시 시퀀스.
        # (auto_pick_pending_class/auto_pick_phase 전역 선언은 위쪽 PICK_OBJECT에서 이미 처리됨)
        if auto_pick_phase != "idle":
            print(f"[VOICE] 자동 집기 진행 중({auto_pick_phase}) — 무시")
            return
        with state_lock:
            auto_pick_pending_class = "수동"
            auto_pick_phase = "ready"
            voice_status = "수동 집기 시작"
        print("[VOICE] 단독 '집어' — 매니퓰 51→52 시퀀스 시작")
        return

    if cmd == "STOP":
        clear_target("음성 정지")
        return

    if cmd == "ALIGN_FORWARD":
        start_heading_align("정면 정렬")
        return

    if cmd == "ROTATE_LEFT":
        deg = abs(float(parsed[1])) if len(parsed) > 1 else ROTATE_DEFAULT_DEG
        start_relative_rotation(deg, f"왼쪽 {deg:.0f}° 회전")
        return

    if cmd == "ROTATE_RIGHT":
        deg = abs(float(parsed[1])) if len(parsed) > 1 else ROTATE_DEFAULT_DEG
        start_relative_rotation(-deg, f"오른쪽 {deg:.0f}° 회전")
        return

    if cmd == "ROTATE_AUTO":
        deg = abs(float(parsed[1])) if len(parsed) > 1 else 360.0
        sign = pick_rotation_direction()  # +1=왼쪽, -1=오른쪽
        side = "왼쪽" if sign > 0 else "오른쪽"
        start_relative_rotation(sign * deg, f"{side} {deg:.0f}° 회전 (자동)")
        return

    move = RELATIVE_MOVE_COMMANDS.get(cmd)
    if move is not None:
        fwd_w, left_w, direction_label = move
        move_cm = float(parsed[1]) if len(parsed) > 1 else RELATIVE_MOVE_MEDIUM_CM
        if move_cm == RELATIVE_MOVE_SHORT_CM:
            dist_word = "조금"
        elif move_cm >= RELATIVE_MOVE_LONG_CM - 1:
            dist_word = "많이"
        else:
            dist_word = ""
        move_label = f"{direction_label} {dist_word} {move_cm:.0f}cm".replace("  ", " ").strip()
        print(f"[VOICE] 명령={cmd} ({move_label})")
        relative_target_from_robot_axes(fwd_w, left_w, move_label, move_cm=move_cm)


def flush_stale_mic_buffer(serial_port):
    """Whisper 처리 등으로 읽기가 밀렸을 때 오래된 오디오를 버림."""
    if serial_port is None:
        return
    try:
        if serial_port.in_waiting > MAX_SERIAL_LAG_BYTES:
            serial_port.reset_input_buffer()
    except Exception:
        pass


def read_esp32_audio(serial_port, chunk_bytes):
    flush_stale_mic_buffer(serial_port)

    sync_buffer = bytearray(serial_port.read(4))
    if len(sync_buffer) < 4:
        return None

    while sync_buffer != SYNC_HEADER:
        next_byte = serial_port.read(1)
        if len(next_byte) == 0:
            return None
        sync_buffer[:-1] = sync_buffer[1:]
        sync_buffer[-1] = next_byte[0]

    raw = serial_port.read(chunk_bytes)
    if len(raw) < chunk_bytes:
        return None
    return raw


def transcribe_speech(model, audio_normalized: np.ndarray) -> str:
    try:
        segments, _ = model.transcribe(
            audio_normalized,
            language="ko",
            task="transcribe",
            beam_size=STT_BEAM_SIZE,
            best_of=1,
            patience=0.5 if STT_FAST else 1.0,
            temperature=0.0,
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.5,
            condition_on_previous_text=False,
            vad_filter=False,
            initial_prompt=STT_PROMPT,
            hotwords=STT_HOTWORDS,
        )
        return "".join(segment.text for segment in segments).strip()
    except RuntimeError as exc:
        if "position encodings" in str(exc).lower() or "position 448" in str(exc):
            print(f"[STT] 오디오/프롬프트 너무 김 — 무시 ({exc})")
            return ""
        raise


def yolo_worker(yolo_model):
    """YOLO 추론 전용 스레드 — 메인 루프가 카메라 fps대로 돌도록 분리.
    메인 루프는 yolo_input_queue로 최신 프레임만 전달, 워커는 결과를
    detected_objects 전역에 atomically 갱신.
    """
    global detected_objects, yolo_busy
    while not stop_event.is_set():
        try:
            frame_local = yolo_input_queue.get(timeout=0.3)
        except queue.Empty:
            continue
        if frame_local is None:
            break

        yolo_busy = True
        try:
            results = yolo_model.predict(
                frame_local,
                conf=YOLO_CONF,
                imgsz=YOLO_IMG_SIZE,
                verbose=False,
            )
        except Exception as exc:
            print(f"[YOLO] 추론 오류: {exc}")
            yolo_busy = False
            continue

        new_objs = []
        with state_lock:
            H_for_yolo = current_H
        if results:
            boxes = results[0].boxes
            for k in range(len(boxes)):
                cls_id = int(boxes.cls[k])
                cls_name = yolo_model.names[cls_id]
                x1, y1, x2, y2 = boxes.xyxy[k].tolist()
                conf = float(boxes.conf[k])
                world_xy = None
                if H_for_yolo is not None:
                    foot = np.array(
                        [[[(x1 + x2) / 2.0, y2]]], dtype=np.float32
                    )
                    world_xy = cv2.perspectiveTransform(
                        foot, H_for_yolo
                    )[0][0].tolist()
                new_objs.append({
                    "cls": cls_name,
                    "bbox": (int(x1), int(y1), int(x2), int(y2)),
                    "conf": conf,
                    "world": (
                        None if world_xy is None
                        else (float(world_xy[0]), float(world_xy[1]))
                    ),
                })
        with state_lock:
            detected_objects = new_objs
        yolo_busy = False


def stt_worker(mic_ser, model):
    global voice_status, mic_muted_by_user, mic_level, mic_threshold_display

    monitor_stream = None
    pa = None
    stt_busy = threading.Event()

    if ENABLE_AUDIO_MONITOR:
        try:
            import pyaudio
            pa = pyaudio.PyAudio()
            monitor_stream = pa.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=RATE,
                output=True,
                frames_per_buffer=CHUNK,
            )
            print("[STT] 스피커 모니터 ON — 말하면 PC에서 바로 들립니다")
        except Exception as exc:
            print(f"[STT] 오디오 모니터 비활성 (pyaudio 필요): {exc}")

    print("[STT] 2초간 조용히 해주세요 (소음 보정)...")
    set_mic_audio(mic_ser, True)
    time.sleep(0.2)
    with mic_lock:
        flush_stale_mic_buffer(mic_ser)

    need_chunks = int(RATE / CHUNK * 2)
    ambient_volumes = []
    for i in range(need_chunks):
        if stop_event.is_set():
            return
        with mic_lock:
            raw = read_esp32_audio(mic_ser, CHUNK_BYTES)
        if raw is None:
            if i == 0:
                time.sleep(0.02)
            continue
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        ambient_volumes.append(np.sqrt(np.mean(audio ** 2)))
        if monitor_stream is not None:
            monitor_stream.write(raw, exception_on_underflow=False)

    if len(ambient_volumes) < need_chunks // 4:
        voice_status = "STT 보정 실패"
        print(f"[STT] 오디오 수신 실패 ({len(ambient_volumes)}/{need_chunks} chunks)")
        print("[STT] cobot-setup.ino 업로드, MIC_PORT, INMP441 배선 확인")
        set_mic_audio(mic_ser, False)
        return

    volume_threshold = np.mean(ambient_volumes) + VOLUME_MARGIN
    ambient_mean = float(np.mean(ambient_volumes))
    silence_threshold = ambient_mean + VOLUME_MARGIN * SILENCE_MARGIN_RATIO
    with state_lock:
        mic_threshold_display = float(volume_threshold)
    print(
        f"[STT] 준비 완료 (모델={MODEL_SIZE}, fast={STT_FAST}, beam={STT_BEAM_SIZE}, "
        f"시작>{volume_threshold:.0f}, 종료<{silence_threshold:.0f}, "
        f"침묵≈{SPEECH_END_SILENCE_CHUNKS * CHUNK_SECONDS:.2f}s)"
    )
    voice_status = "음성 명령 대기 (m=STT 음소거)"

    audio_buffer = []
    pre_roll_buffer = deque(maxlen=PRE_ROLL_CHUNKS)
    is_recording = False
    loud_run = 0
    silent_run = 0

    def run_stt(buffer_chunks):
        if not buffer_chunks:
            return

        t_total = time.time()
        audio_np = np.concatenate(buffer_chunks)
        if len(audio_np) / RATE < MIN_AUDIO_SECONDS:
            return

        peak = speech_peak(audio_np)
        if peak < MIN_SPEECH_PEAK:
            print(f"[STT] 소리 너무 작음 (peak={peak:.0f}) — 무시")
            return

        trimmed = cap_audio_for_stt(trim_speech_audio(audio_np))
        t_whisper = time.time()
        try:
            text = transcribe_speech(model, prepare_audio_for_stt(trimmed))
        except Exception as exc:
            print(f"[STT] 변환 실패: {exc}")
            return
        whisper_sec = time.time() - t_whisper

        if text:
            if is_whisper_hallucination(text):
                print(f"[STT] 환각 의심 — 무시: {text}")
            else:
                print(f"[STT] 인식: {text} (whisper {whisper_sec:.2f}s)")
                parsed = parse_voice_command(text)
                if parsed:
                    handle_voice_command(parsed)
                    print(f"[STT] 명령 실행까지 {time.time() - t_total:.2f}s")
                else:
                    print("[STT] 알 수 없는 명령")

    def start_stt_async(buffer_chunks):
        if stt_busy.is_set():
            return

        chunks_copy = [chunk.copy() for chunk in buffer_chunks]
        stt_busy.set()
        voice_status = "변환 중..."

        def worker():
            global voice_status
            try:
                run_stt(chunks_copy)
            finally:
                with mic_lock:
                    flush_stale_mic_buffer(mic_ser)
                stt_busy.clear()
                if not stt_paused:
                    voice_status = "음성 명령 대기 (m=STT 음소거)"

        threading.Thread(target=worker, daemon=True).start()

    def finish_recording(reason: str):
        nonlocal is_recording, loud_run, silent_run, audio_buffer
        if not audio_buffer:
            is_recording = False
            loud_run = 0
            silent_run = 0
            return
        print(f"[STT] 녹음 종료 ({reason}, {len(audio_buffer)} chunks, "
              f"{len(audio_buffer) * CHUNK_SECONDS:.2f}s)")
        start_stt_async(audio_buffer)
        audio_buffer = []
        is_recording = False
        loud_run = 0
        silent_run = 0
        pre_roll_buffer.clear()

    while not stop_event.is_set():
        with mic_lock:
            raw = read_esp32_audio(mic_ser, CHUNK_BYTES)

        if raw is None:
            continue

        if monitor_stream is not None:
            monitor_stream.write(raw, exception_on_underflow=False)

        audio = np.frombuffer(raw, dtype=np.int16)
        volume = np.sqrt(np.mean(audio.astype(np.float32) ** 2))
        with state_lock:
            mic_level = float(volume)

        if stt_paused or stt_busy.is_set():
            pre_roll_buffer.append(audio.copy())
            continue

        is_loud = volume > volume_threshold
        is_quiet = volume < silence_threshold

        if not is_recording:
            if is_loud:
                loud_run += 1
            else:
                loud_run = 0

            if loud_run >= SPEECH_START_CHUNKS:
                is_recording = True
                silent_run = 0
                voice_status = "듣는 중..."
                audio_buffer = [chunk.copy() for chunk in pre_roll_buffer]
                audio_buffer.append(audio.copy())
                print(f"[STT] 말 시작 감지 (pre-roll {len(pre_roll_buffer)} chunks)")
            else:
                pre_roll_buffer.append(audio.copy())
            continue

        audio_buffer.append(audio.copy())

        if is_quiet:
            silent_run += 1
        else:
            silent_run = 0

        if len(audio_buffer) >= MAX_SPEECH_CHUNKS:
            finish_recording("최대 길이")
        elif silent_run >= SPEECH_END_SILENCE_CHUNKS and len(audio_buffer) >= MIN_SPEECH_CHUNKS:
            finish_recording("침묵 감지")

    if monitor_stream is not None:
        monitor_stream.stop_stream()
        monitor_stream.close()
    if pa is not None:
        pa.terminate()


def set_mic_audio(mic_ser, enabled: bool):
    if mic_ser is None:
        return
    cmd = b"AUDIO=ON\n" if enabled else b"AUDIO=OFF\n"
    with mic_lock:
        mic_ser.write(cmd)
        mic_ser.flush()


def send_motor(motor_ser, vx, vy, omega):
    if motor_ser is None:
        return False
    if MOTOR_DRIVE_INVERT:
        # 모터의 휠 정방향이 비전의 머리 방향과 180° 어긋난 경우 vx, vy 반전.
        # omega는 회전축이 동일해 반전 불필요.
        vx = -vx
        vy = -vy
    cmd = f"{vx:.3f},{vy:.3f},{omega:.3f}\n"
    try:
        motor_ser.write(cmd.encode())
        motor_ser.flush()
        if DEBUG_MOTOR:
            print(f"[TX] {cmd.strip()}")
        return True
    except Exception as exc:
        print(f"[TX FAIL] {exc}")
        return False


def manip_button_rects(frame_w, frame_h):
    """우측 하단 매니퓰 버튼 (label, kind, value, x1, y1, x2, y2). 인덱스 0이 최하단."""
    x2 = frame_w - MANIP_BTN_MARGIN
    x1 = x2 - MANIP_BTN_W
    rects = []
    for i, (label, kind, value) in enumerate(MANIP_BUTTONS):
        y2 = frame_h - MANIP_BTN_MARGIN - i * (MANIP_BTN_H + MANIP_BTN_GAP)
        y1 = y2 - MANIP_BTN_H
        rects.append((label, kind, value, x1, y1, x2, y2))
    return rects


def manip_hit_test(x, y, frame_w, frame_h):
    """클릭한 (x,y)에 해당하는 버튼 (label, kind, value) 반환. 없으면 None."""
    for label, kind, value, x1, y1, x2, y2 in manip_button_rects(frame_w, frame_h):
        if x1 <= x <= x2 and y1 <= y <= y2:
            return (label, kind, value)
    return None


def send_manipulator(motor_ser, cmd_id, base_angle=None, mac=None):
    """매니퓰레이터 명령. ESP-NOW struct{baseAngle, cmdNumber} 직렬화 포맷.
    base_angle=None이면 현재 manip_base_angle 사용."""
    if motor_ser is None:
        return False
    mac_str = (mac or MANIP_MAC).strip().lower()
    angle = manip_base_angle if base_angle is None else int(base_angle)
    angle = max(MANIP_BASE_ANGLE_MIN, min(MANIP_BASE_ANGLE_MAX, angle))
    line = f"M,{mac_str},{angle},{int(cmd_id)}\n"
    try:
        motor_ser.write(line.encode())
        motor_ser.flush()
        print(f"[TX-M] {mac_str} angle={angle} cmd={cmd_id}")
        return True
    except Exception as exc:
        print(f"[TX-M FAIL] {exc}")
        return False


def draw_manip_ui(frame, flash_cmd=None):
    h, w = frame.shape[:2]
    panel_x1 = w - MANIP_BTN_MARGIN - MANIP_BTN_W - 6
    panel_y1 = (
        h - MANIP_BTN_MARGIN
        - len(MANIP_BUTTONS) * (MANIP_BTN_H + MANIP_BTN_GAP)
        + MANIP_BTN_GAP
        - 38
    )
    cv2.rectangle(
        frame,
        (panel_x1, max(0, panel_y1)),
        (w - 4, h - 4),
        (40, 40, 40),
        -1,
    )
    # 헤더: 현재 baseAngle / toggle 다음 명령 표시
    cv2.putText(
        frame,
        f"Manip a={manip_base_angle}",
        (panel_x1 + 4, max(14, panel_y1 + 14)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (200, 200, 200),
        1,
    )
    cv2.putText(
        frame,
        f"next:{manip_toggle_state}",
        (panel_x1 + 4, max(28, panel_y1 + 28)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (160, 220, 160),
        1,
    )
    for label, kind, value, x1, y1, x2, y2 in manip_button_rects(w, h):
        active = flash_cmd == label
        if kind == "toggle":
            display = f"{label} {manip_toggle_state}"
            fill = (40, 130, 200) if active else (40, 90, 140)
        elif kind in ("angle_inc", "angle_dec"):
            display = label
            fill = (50, 140, 80) if active else (40, 90, 60)
        elif kind == "angle_center":
            display = label
            fill = (140, 110, 50) if active else (90, 70, 30)
        else:
            display = str(value)
            fill = (0, 180, 0) if active else (70, 70, 120)
        cv2.rectangle(frame, (x1, y1), (x2, y2), fill, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (220, 220, 220), 1)
        font_scale = 0.55 if len(display) > 2 else 0.65
        tw = cv2.getTextSize(display, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0][0]
        tx = x1 + (x2 - x1 - tw) // 2
        ty = y1 + (y2 - y1 + 12) // 2
        cv2.putText(
            frame, display, (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2,
        )
    short_mac = MANIP_MAC[-8:] if len(MANIP_MAC) >= 8 else MANIP_MAC
    cv2.putText(
        frame,
        f"...{short_mac}",
        (panel_x1 + 2, h - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (160, 160, 160),
        1,
    )
    if manip_status:
        cv2.putText(
            frame,
            manip_status,
            (panel_x1 - 180, h - MANIP_BTN_MARGIN - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 255, 180),
            1,
        )


def mouse_callback(event, x, y, flags, param):
    global target_pos, voice_status, target_planned_dist, target_heading_deg
    global rotate_anchor_pos, body_move_target, go_marker_id, target_object_class
    global manip_status, manip_flash_cmd, manip_flash_until
    global manip_base_angle, manip_toggle_state
    motor_ser = param
    if event == cv2.EVENT_LBUTTONDOWN:
        fw, fh = ui_frame_wh
        hit = manip_hit_test(x, y, fw, fh)
        if hit is not None:
            label, kind, value = hit
            if kind == "cmd":
                ok = send_manipulator(motor_ser, value)
                status_txt = f"Manip {value} {'OK' if ok else 'FAIL'}"
            elif kind == "toggle":
                cmd_to_send = manip_toggle_state
                ok = send_manipulator(motor_ser, cmd_to_send)
                manip_toggle_state = 52 if manip_toggle_state == 51 else 51
                status_txt = f"Manip TOG→{cmd_to_send} {'OK' if ok else 'FAIL'}"
            elif kind == "angle_inc":
                manip_base_angle = min(MANIP_BASE_ANGLE_MAX, manip_base_angle + MANIP_ANGLE_STEP)
                ok = True
                status_txt = f"Angle={manip_base_angle}"
            elif kind == "angle_dec":
                manip_base_angle = max(MANIP_BASE_ANGLE_MIN, manip_base_angle - MANIP_ANGLE_STEP)
                ok = True
                status_txt = f"Angle={manip_base_angle}"
            elif kind == "angle_center":
                manip_base_angle = MANIP_BASE_ANGLE_INIT
                ok = True
                status_txt = f"Angle={manip_base_angle}"
            else:
                ok = False
                status_txt = "Manip ??"
            with state_lock:
                manip_status = status_txt
                manip_flash_cmd = label
                manip_flash_until = time.time() + 0.35
                voice_status = status_txt
            return
    if event == cv2.EVENT_LBUTTONDOWN and current_H is not None:
        point = np.array([[[x, y]]], dtype=np.float32)
        pos = cv2.perspectiveTransform(point, current_H)[0][0]
        with state_lock:
            target_pos = pos.copy()
            target_planned_dist = None
            target_heading_deg = None
            rotate_anchor_pos = None
            body_move_target = None
            go_marker_id = None
            target_object_class = None
            voice_status = "클릭 목적지"
        print(f"[CLICK] X={pos[0]:.1f}cm, Y={pos[1]:.1f}cm")


def process_voice_queue():
    while True:
        try:
            parsed = voice_cmd_queue.get_nowait()
        except queue.Empty:
            break
        handle_voice_command(parsed)


def main():
    global target_pos, target_planned_dist, target_heading_deg, rotate_anchor_pos, body_move_target, rotate_task
    global current_H, robot_pos, marker_world, go_marker_id, voice_status
    global detected_objects, target_object_class
    global stt_paused, mic_muted_by_user
    global ui_frame_wh, manip_flash_cmd, manip_flash_until
    global ROBOT_MARKER_TOP, MOTOR_DRIVE_INVERT
    global manip_base_angle, manip_toggle_state
    global auto_pick_pending_class, auto_pick_phase, auto_pick_phase_start, auto_pick_target_angle
    global manip_raw_pending

    print(f"[INIT] Whisper {MODEL_SIZE} 로딩...")
    model = None
    if ENABLE_STT:
        from faster_whisper import WhisperModel
        model = WhisperModel(MODEL_SIZE, device="cpu", compute_type=COMPUTE_TYPE)
    else:
        print("[INIT] STT 비활성 — Whisper 로딩 생략")

    yolo_model = None
    if ENABLE_YOLO:
        try:
            from ultralytics import YOLO
            print(f"[INIT] YOLO {YOLO_MODEL} 로딩...")
            yolo_model = YOLO(YOLO_MODEL)
            try:
                yolo_model.fuse()
            except Exception:
                pass
            print(
                f"[OK] YOLO 준비 완료 ({YOLO_MODEL}, conf>{YOLO_CONF}, "
                f"imgsz={YOLO_IMG_SIZE}, every {YOLO_INTERVAL} frame, "
                f"self_r={ROBOT_SELF_EXCLUSION_RADIUS:.0f}cm, "
                f"self_bbox={'ON' if ROBOT_SELF_USE_BBOX_CONTAINS else 'OFF'}, "
                f"ignore={sorted(ROBOT_SELF_ALWAYS_IGNORE) or '∅'})"
            )
        except Exception as exc:
            print(f"[YOLO] 비활성 (ultralytics 설치 필요): {exc}")
            yolo_model = None
    else:
        print("[INIT] YOLO 비활성 — ENABLE_YOLO=1로 켜기")

    motor_ser = None
    mic_ser = None

    try:
        motor_ser = serial.Serial(MOTOR_PORT, MOTOR_BAUD, timeout=0.1)
        time.sleep(2)
        print(f"[OK] Motor {MOTOR_PORT} @ {MOTOR_BAUD} (espnow-bridge.ino)")
    except Exception as exc:
        print(f"[FAIL] Motor serial: {exc}")
        return

    if ENABLE_STT:
        try:
            mic_ser = serial.Serial(MIC_PORT, MIC_BAUD, timeout=0.05)
            time.sleep(0.5)
            print(f"[OK] Mic {MIC_PORT} @ {MIC_BAUD} (cobot-setup.ino)")
            with mic_lock:
                flush_stale_mic_buffer(mic_ser)
        except Exception as exc:
            print(f"[FAIL] Mic serial: {exc}")
            print(f"       MIC_PORT={MIC_PORT} 확인 후 cobot-setup.ino 업로드")
            motor_ser.close()
            return

    send_motor(motor_ser, 0.0, 0.0, 0.0)
    print("[TEST] motor stop sent")

    if ENABLE_STT:
        stt_thread = threading.Thread(target=stt_worker, args=(mic_ser, model), daemon=True)
        stt_thread.start()
    else:
        print("[INFO] ENABLE_STT=0 — 음성 스레드 생략")

    if yolo_model is not None:
        yolo_thread = threading.Thread(target=yolo_worker, args=(yolo_model,), daemon=True)
        yolo_thread.start()
        print("[OK] YOLO 워커 스레드 시작 — 메인 루프 비차단")

    cap = cv2.VideoCapture(1)
    cv2.namedWindow("Mecanum Control")
    cv2.setMouseCallback("Mecanum Control", mouse_callback, motor_ser)

    print("--- cobot.py (dual ESP32) ---")
    print(f"  Motor: {MOTOR_PORT} @ {MOTOR_BAUD} -> espnow-bridge -> mecanum")
    btn_summary = ",".join(b[0] for b in MANIP_BUTTONS)
    print(
        f"  Manip: M,<mac>,<angle>,<cmd> via bridge | MAC={MANIP_MAC} "
        f"| UI: [{btn_summary}] | 음성 'X 집어/잡아' = 자동 집기"
    )
    if ENABLE_STT:
        print(f"  Mic:   {MIC_PORT} @ {MIC_BAUD} -> cobot-setup (audio only)")
        if ENABLE_AUDIO_MONITOR:
            print("  Mic monitor: PC 스피커로 실시간 재생 ON")
        print("  click + voice | f: 머리방향 토글 | r: 모터반전 토글 | m: STT 음소거 | q: quit")
    else:
        print("  click only — STT: ENABLE_STT=1 + mic ESP")

    last_cmd = None
    last_tx_ok = True
    motor_info = "idle"
    last_motor_send = 0.0
    yolo_frame_count = 0
    camera_world_pos = None  # 4코너 solvePnP로 추정한 카메라 월드 위치 (Cx, Cy, Cz, EMA)
    body_move_min_dist = None  # body_move 진행 중 가장 가까웠던 거리 (정체 감지용)
    body_move_min_dist_time = 0.0
    last_body_move_ref = None
    # 회전 누적 각도 추적 (360° 이상 회전 지원용 — wrap 없이 누적)
    rotate_prev_angle = None
    rotate_cumulative = 0.0
    rotate_task_ref = None
    # 진단 로그 throttle — 같은 사유로 매 프레임 찍히면 시끄러우니 1.5초 간격
    last_obstacle_warn_time = 0.0
    last_no_robot_warn_time = 0.0

    while True:
        process_voice_queue()

        # 자동 집기 시퀀스 진행
        #   ready    → (angle=90, cmd=51) 즉시 송신, lowering으로
        #   lowering → AUTO_PICK_LOWER_DELAY 후 (angle=90, cmd=52) 송신, grabbing으로
        #   grabbing → AUTO_PICK_GRAB_DELAY 후 idle
        # 핵심: 51과 52 사이 간격은 매니퓰레이터 시나리오 51 동작이 끝날 만큼 충분히 길어야 함.
        now_pick = time.time()
        if auto_pick_phase == "ready":
            auto_pick_target_angle = MANIP_BASE_ANGLE_INIT
            manip_base_angle = auto_pick_target_angle
            # 시리얼 송신 직전 잔여 모터 명령이 한꺼번에 몰리지 않게 잠시 정지 송신.
            send_motor(motor_ser, 0.0, 0.0, 0.0)
            send_manipulator(motor_ser, 51, base_angle=auto_pick_target_angle)
            auto_pick_phase = "lowering"
            auto_pick_phase_start = now_pick
            cls_label = auto_pick_pending_class or ""
            print(
                f"[AUTO PICK] '{cls_label}' 집기 시작 — (angle={auto_pick_target_angle}, cmd=51) "
                f"송신 — {AUTO_PICK_LOWER_DELAY:.1f}s 대기 후 52 송신"
            )
            with state_lock:
                auto_pick_pending_class = None
                voice_status = "자동 집기: 내리는 중"
        elif auto_pick_phase == "lowering" and now_pick - auto_pick_phase_start > AUTO_PICK_LOWER_DELAY:
            elapsed = now_pick - auto_pick_phase_start
            send_manipulator(motor_ser, 52, base_angle=auto_pick_target_angle)
            auto_pick_phase = "grabbing"
            auto_pick_phase_start = now_pick
            print(
                f"[AUTO PICK] (angle={auto_pick_target_angle}, cmd=52) 송신 "
                f"— 51 이후 {elapsed:.2f}s 경과"
            )
            with state_lock:
                voice_status = "자동 집기: 집는 중"
        elif auto_pick_phase == "grabbing" and now_pick - auto_pick_phase_start > AUTO_PICK_GRAB_DELAY:
            auto_pick_phase = "idle"
            print(f"[AUTO PICK] 시퀀스 완료 (총 {AUTO_PICK_LOWER_DELAY + AUTO_PICK_GRAB_DELAY:.1f}s)")
            with state_lock:
                voice_status = "자동 집기 완료"

        # 단발 매니퓰 명령 ("잡아줘"=51 / "내려놔줘"=52) — voice 핸들러가 큐잉, 여기서 송신
        if manip_raw_pending is not None:
            cmd_to_send = int(manip_raw_pending)
            angle = MANIP_BASE_ANGLE_INIT
            manip_base_angle = angle
            # 직전 모터 명령이 시리얼 버퍼에 남아 매니퓰 명령과 뭉치지 않게 정지 송신.
            send_motor(motor_ser, 0.0, 0.0, 0.0)
            send_manipulator(motor_ser, cmd_to_send, base_angle=angle)
            label = {51: "잡아", 52: "내려놔"}.get(cmd_to_send, f"cmd={cmd_to_send}")
            print(f"[MANIP] 단발 송신 — (angle={angle}, cmd={cmd_to_send}) [{label}]")
            with state_lock:
                manip_raw_pending = None
                voice_status = f"매니퓰 송신: {label}"

        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        new_mtx, _ = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (w, h), 1, (w, h))
        frame = cv2.undistort(frame, camera_matrix, dist_coeffs, None, new_mtx)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)

        # 로봇 마커의 픽셀 중심을 미리 계산 (self 판별에 사용)
        robot_marker_pix = None
        if ids is not None:
            for i, m_id in enumerate(ids.flatten()):
                if m_id == ROBOT_ID:
                    robot_marker_pix = (
                        float(np.mean(corners[i][0][:, 0])),
                        float(np.mean(corners[i][0][:, 1])),
                    )
                    break

        # YOLO: 워커 스레드에 최신 프레임만 전달 (메인 루프 블로킹 X)
        if yolo_model is not None:
            yolo_frame_count += 1
            if yolo_frame_count % YOLO_INTERVAL == 0 and not yolo_busy:
                try:
                    yolo_input_queue.put_nowait(frame.copy())
                except queue.Full:
                    pass  # 워커가 아직 직전 프레임 처리 중 — 그냥 스킵

        def _is_self_detection(obj, rp, rpix):
            """YOLO 검출이 로봇 자기 자신/매니퓰을 잘못 잡은 것인지 판정."""
            # 1) 절대 등장하지 않을 클래스 — 어디서 잡혀도 무시 (실내 환경 기준)
            if obj["cls"] in ROBOT_SELF_ALWAYS_IGNORE:
                return True
            # 2) bbox 안에 로봇 마커 픽셀이 들어 있으면 self
            if (
                ROBOT_SELF_USE_BBOX_CONTAINS
                and rpix is not None
            ):
                bx1, by1, bx2, by2 = obj["bbox"]
                rpx, rpy = rpix
                if bx1 <= rpx <= bx2 and by1 <= rpy <= by2:
                    return True
            # 3) 월드 좌표 거리 기반(기존 로직)
            if rp is not None and obj["world"] is not None:
                rx0, ry0, _ = rp
                if math.hypot(rx0 - obj["world"][0], ry0 - obj["world"][1]) < ROBOT_SELF_EXCLUSION_RADIUS:
                    return True
            return False

        # 화면에 검출 박스 그리기 (매 프레임)
        with state_lock:
            local_objects = list(detected_objects)
            local_target_class = target_object_class
            local_robot_pos_draw = robot_pos  # 직전 프레임 위치로 self 표시 (시각화용)
        for obj in local_objects:
            x1, y1, x2, y2 = obj["bbox"]
            is_target = obj["cls"] == local_target_class
            # 로봇 자기 자신으로 판단되는 검출인지 (장애물 계산과 동일 기준)
            is_self = (
                not is_target
                and _is_self_detection(obj, local_robot_pos_draw, robot_marker_pix)
            )
            in_obstacle = (
                not is_target
                and not is_self
                and (OBSTACLE_CLASSES is None or obj["cls"] in OBSTACLE_CLASSES)
            )
            if is_target:
                color = (0, 255, 0)       # 초록 = 추적 대상
            elif is_self:
                color = (255, 200, 0)     # 하늘 = 자기 자신 (무시)
            elif in_obstacle:
                color = (0, 0, 255)       # 빨강 = 장애물
            else:
                color = (180, 180, 180)   # 회색 = 무시
            label = f"{obj['cls']} {obj['conf']:.2f}" + (" [self]" if is_self else "")
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame, label,
                (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
            )

        if ids is not None:
            ids_flat = ids.flatten()
            marker_data = {}
            obj_points = np.array([
                [-MARKER_LENGTH / 2,  MARKER_LENGTH / 2, 0],
                [ MARKER_LENGTH / 2,  MARKER_LENGTH / 2, 0],
                [ MARKER_LENGTH / 2, -MARKER_LENGTH / 2, 0],
                [-MARKER_LENGTH / 2, -MARKER_LENGTH / 2, 0],
            ], dtype=np.float32)

            for i, m_id in enumerate(ids_flat):
                success, _, tvec = cv2.solvePnP(
                    obj_points, corners[i][0], new_mtx, np.zeros((5, 1))
                )
                if success:
                    center_pix = np.mean(corners[i][0], axis=0)
                    marker_data[m_id] = {
                        "pixel": center_pix,
                        "tvec": tvec.flatten(),
                        "corners": corners[i][0],
                    }

            field_ready = all(m_id in marker_data for m_id in AREA_IDS)
            H_nav = None
            if field_ready:
                width_cm = np.linalg.norm(marker_data[0]["tvec"] - marker_data[1]["tvec"]) * 100
                height_cm = np.linalg.norm(marker_data[0]["tvec"] - marker_data[3]["tvec"]) * 100

                src_pts = np.array([marker_data[m_id]["pixel"] for m_id in AREA_IDS], dtype=np.float32)
                dst_pts = np.array([
                    [0, 0],
                    [width_cm, 0],
                    [width_cm, height_cm],
                    [0, height_cm],
                ], dtype=np.float32)
                H_nav, _ = cv2.findHomography(src_pts, dst_pts)

                # 카메라 월드 위치 추정 (4코너 floor 좌표 ↔ 픽셀 → solvePnP)
                # solvePnP는 프레임마다 노이즈가 있어 EMA로 평활.
                if PARALLAX_CORRECTION:
                    try:
                        world_corners = np.array([
                            [0, 0, 0],
                            [width_cm, 0, 0],
                            [width_cm, height_cm, 0],
                            [0, height_cm, 0],
                        ], dtype=np.float32)
                        ok_pnp, rvec_w, tvec_w = cv2.solvePnP(
                            world_corners, src_pts, new_mtx, np.zeros((5, 1))
                        )
                        if ok_pnp:
                            R_wc, _ = cv2.Rodrigues(rvec_w)
                            cam_pos = (-R_wc.T @ tvec_w).flatten()
                            cz = float(max(cam_pos[2], 1.0))
                            new_cam = (
                                float(cam_pos[0]), float(cam_pos[1]), cz,
                            )
                            if camera_world_pos is None:
                                camera_world_pos = new_cam
                            else:
                                a = 0.05  # 강한 EMA — 95% 과거값 유지
                                camera_world_pos = (
                                    camera_world_pos[0] * (1 - a) + new_cam[0] * a,
                                    camera_world_pos[1] * (1 - a) + new_cam[1] * a,
                                    camera_world_pos[2] * (1 - a) + new_cam[2] * a,
                                )
                    except Exception:
                        pass

                with state_lock:
                    current_H = H_nav
                    marker_world = {}
                    for m_id in PLACE_MARKER_IDS:
                        if m_id in marker_data:
                            pix = np.array([[marker_data[m_id]["pixel"]]], dtype=np.float32)
                            marker_world[m_id] = cv2.perspectiveTransform(pix, H_nav)[0][0].copy()

                cv2.polylines(frame, [src_pts.astype(int)], True, (0, 255, 255), 2)

                for m_id, pos in marker_world.items():
                    pix = cv2.perspectiveTransform(
                        np.array([[[pos[0], pos[1]]]], dtype=np.float32),
                        np.linalg.inv(H_nav),
                    )[0][0]
                    cv2.putText(
                        frame, f"P{m_id}",
                        (int(pix[0]) - 10, int(pix[1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2,
                    )
            else:
                with state_lock:
                    H_nav = current_H

            if ROBOT_ID in marker_data and H_nav is not None:
                robot_pix = marker_data[ROBOT_ID]["pixel"]
                robot_pt = cv2.perspectiveTransform(
                    np.array([[robot_pix]], dtype=np.float32), H_nav
                )[0][0]
                rx_app, ry_app = float(robot_pt[0]), float(robot_pt[1])
                rx, ry = rx_app, ry_app

                c = marker_data[ROBOT_ID]["corners"]
                # 마커 부착 방향에 따라 "앞" 변을 결정.
                # tail = 마커가 엉덩이 쪽(박스 쪽)에 뒤집혀 붙어있으므로
                # 마커의 아래변(c2~c3)이 실제 로봇의 머리 방향이 됨.
                if ROBOT_MARKER_TOP == "head":
                    front_pix = (c[0] + c[1]) / 2.0
                    rear_pix = (c[2] + c[3]) / 2.0
                else:  # "tail"
                    front_pix = (c[2] + c[3]) / 2.0
                    rear_pix = (c[0] + c[1]) / 2.0
                trans_pts = cv2.perspectiveTransform(
                    np.array([front_pix, rear_pix], dtype=np.float32).reshape(2, 1, 2), H_nav
                )
                f_real, r_real = trans_pts[0][0], trans_pts[1][0]
                robot_angle = compute_robot_angle_deg(f_real, r_real)

                # 시차(parallax) 보정 — 로봇 마커 높이 h만큼 카메라 쪽으로 당겨줌.
                # 카메라(Cx,Cy,Cz)에서 본 광선이 바닥(z=0)에 닿는 점 = rx_app, ry_app
                # 실제 마커는 z=h 평면에 있으므로 (Cz-h)/Cz 비율로 카메라 방향으로 이동.
                # solvePnP가 불안정하면(Cz 너무 작거나 factor 작으면) 보정 건너뜀.
                if (
                    PARALLAX_CORRECTION
                    and camera_world_pos is not None
                    and ROBOT_MARKER_HEIGHT_CM > 0
                    and camera_world_pos[2] >= PARALLAX_MIN_CAM_HEIGHT_CM
                ):
                    Cx, Cy, Cz = camera_world_pos
                    factor = (Cz - ROBOT_MARKER_HEIGHT_CM) / Cz
                    if factor >= PARALLAX_MIN_FACTOR:
                        rx = Cx + (rx_app - Cx) * factor
                        ry = Cy + (ry_app - Cy) * factor
                        # 회전각은 두 점이 같은 비율로 줄어 원점만 평행이동되므로 각도 불변.

                with state_lock:
                    robot_pos = (float(rx), float(ry), float(robot_angle))

                with state_lock:
                    local_target = None if target_pos is None else target_pos.copy()
                    local_planned_dist = target_planned_dist
                    local_target_heading = target_heading_deg
                    local_rotate_anchor = rotate_anchor_pos
                    local_rotate_task = rotate_task
                    local_body_move = body_move_target
                    local_go_marker = go_marker_id
                    local_marker_world = dict(marker_world)
                    local_target_class = target_object_class
                    local_objects_for_avoid = list(detected_objects)
                    local_auto_pick_class = auto_pick_pending_class
                    status = voice_status

                # 보정 시각화: 외관 위치(연한 회색) → 보정 위치(녹색)
                if (
                    PARALLAX_CORRECTION
                    and camera_world_pos is not None
                    and ROBOT_MARKER_HEIGHT_CM > 0
                    and (abs(rx - rx_app) > 0.5 or abs(ry - ry_app) > 0.5)
                ):
                    H_inv_show = np.linalg.inv(H_nav)
                    corrected_pix = cv2.perspectiveTransform(
                        np.array([[[rx, ry]]], dtype=np.float32), H_inv_show,
                    )[0][0]
                    cv2.circle(
                        frame, tuple(robot_pix.astype(int)), 5, (180, 180, 180), 1,
                    )
                    cv2.circle(
                        frame, tuple(corrected_pix.astype(int)), 5, (0, 255, 0), 2,
                    )
                    cv2.line(
                        frame,
                        tuple(robot_pix.astype(int)),
                        tuple(corrected_pix.astype(int)),
                        (0, 200, 0), 1,
                    )

                # 장애물(YOLO 검출): 추적 대상 클래스 + 자기 자신 검출 제외
                nearest_obstacle = None
                nearest_obstacle_dist = float("inf")
                if ENABLE_OBSTACLE_AVOIDANCE:
                    rp_for_check = (rx, ry, 0.0)
                    for obj in local_objects_for_avoid:
                        if obj["cls"] == local_target_class:
                            continue
                        if OBSTACLE_CLASSES is not None and obj["cls"] not in OBSTACLE_CLASSES:
                            continue
                        if obj["world"] is None:
                            continue
                        # 로봇 자기 자신/매니퓰을 장애물로 잘못 잡는 경우 제외
                        if _is_self_detection(obj, rp_for_check, robot_marker_pix):
                            continue
                        ox, oy = obj["world"]
                        d = math.hypot(rx - ox, ry - oy)
                        if d < nearest_obstacle_dist:
                            nearest_obstacle_dist = d
                            nearest_obstacle = obj

                if not ENABLE_OBSTACLE_AVOIDANCE or nearest_obstacle is None:
                    obstacle_brake = 1.0
                elif nearest_obstacle_dist <= OBSTACLE_BRAKE_RADIUS:
                    obstacle_brake = 0.0
                elif nearest_obstacle_dist >= OBSTACLE_SLOW_RADIUS:
                    obstacle_brake = 1.0
                else:
                    obstacle_brake = (
                        (nearest_obstacle_dist - OBSTACLE_BRAKE_RADIUS)
                        / max(1e-3, OBSTACLE_SLOW_RADIUS - OBSTACLE_BRAKE_RADIUS)
                    )

                # 진단: 활성 명령이 있는데 장애물이 감속/정지시킬 때만 알림
                if (
                    obstacle_brake < 0.999
                    and nearest_obstacle is not None
                    and (local_body_move is not None or local_target is not None or local_rotate_task is not None)
                ):
                    _now = time.time()
                    if _now - last_obstacle_warn_time > 1.5:
                        action = "정지" if obstacle_brake <= 0.001 else f"감속×{obstacle_brake:.2f}"
                        print(
                            f"[BLOCKED] 장애물 '{nearest_obstacle['cls']}' "
                            f"{nearest_obstacle_dist:.0f}cm — {action} "
                            f"(끄려면 환경변수 ENABLE_OBSTACLE_AVOIDANCE=0)"
                        )
                        last_obstacle_warn_time = _now

                if nearest_obstacle is not None:
                    ox_pix = (nearest_obstacle["bbox"][0] + nearest_obstacle["bbox"][2]) // 2
                    oy_pix = nearest_obstacle["bbox"][3]
                    cv2.line(
                        frame,
                        tuple(robot_pix.astype(int)),
                        (int(ox_pix), int(oy_pix)),
                        (0, 0, 255) if obstacle_brake < 1.0 else (120, 120, 120), 2,
                    )
                    cv2.putText(
                        frame,
                        f"obs {nearest_obstacle['cls']} {nearest_obstacle_dist:.0f}cm "
                        f"x{obstacle_brake:.2f}",
                        (20, h - 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 0, 255) if obstacle_brake < 1.0 else (200, 200, 200), 2,
                    )

                # 로봇 머리 방향 표시 — 어느 쪽이 "앞"인지 한눈에 확인용
                head_len_cm = 25.0
                hx_world = rx + head_len_cm * math.cos(math.radians(robot_angle))
                hy_world = ry + head_len_cm * math.sin(math.radians(robot_angle))
                head_pix = cv2.perspectiveTransform(
                    np.array([[[rx, ry]], [[hx_world, hy_world]]], dtype=np.float32),
                    np.linalg.inv(H_nav),
                )
                cv2.arrowedLine(
                    frame,
                    tuple(head_pix[0][0].astype(int)),
                    tuple(head_pix[1][0].astype(int)),
                    (0, 255, 255), 3, tipLength=0.3,
                )
                cv2.putText(
                    frame, "HEAD",
                    tuple((head_pix[1][0] + np.array([5, -5])).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2,
                )

                drive_label = "REV" if MOTOR_DRIVE_INVERT else "FWD"
                cv2.putText(
                    frame,
                    f"Robot: {rx:.1f}, {ry:.1f}cm | Angle: {robot_angle:.1f}deg "
                    f"| head={ROBOT_MARKER_TOP}(f) | drive={drive_label}(r)",
                    (20, h - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                )
                cv2.putText(
                    frame, f"Voice: {status}",
                    (20, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2,
                )

                if local_rotate_task is not None:
                    H_inv = np.linalg.inv(H_nav)
                    rotate_done = False
                    err_angle = 0.0
                    motor_info = "rotate"

                    if local_rotate_task[0] == "delta":
                        _, start_a, delta_cmd = local_rotate_task
                        # 누적 회전각: 매 프레임 이전 각도에서의 작은 변화를 합산.
                        # signed_angle_delta는 ±180°로 wrap되므로 360° 회전을 직접
                        # 검출 못함 → 직전 각도(prev_angle)와의 작은 델타를 누적.
                        if (
                            rotate_prev_angle is None
                            or rotate_task_ref != local_rotate_task
                        ):
                            rotate_prev_angle = robot_angle
                            rotate_cumulative = 0.0
                            rotate_task_ref = local_rotate_task
                        else:
                            small_delta = signed_angle_delta_deg(
                                robot_angle, rotate_prev_angle
                            )
                            # 비정상 점프 방지(한 프레임에 90° 이상 변화는 노이즈로 간주)
                            if abs(small_delta) < 90.0:
                                rotate_cumulative += small_delta
                            rotate_prev_angle = robot_angle

                        turned_raw = rotate_cumulative
                        turned = turned_raw * ROTATE_VISION_CALIB
                        err_remaining = delta_cmd - turned
                        err_angle = err_remaining
                        goal_heading = start_a + delta_cmd
                        motor_info = (
                            f"rot Δ{delta_cmd:+.0f}° "
                            f"done{turned:+.1f}(raw{turned_raw:+.1f})"
                        )

                        if abs(turned) >= abs(delta_cmd) - ALIGN_ANGLE_TOLERANCE:
                            rotate_done = True
                        # 잘못된 방향 회전 종료: 비전 노이즈/관성 오신호 방지
                        # — 임계값을 충분히 크게(20°) 잡고, 명령거리도 같이 고려
                        elif (
                            delta_cmd != 0
                            and (turned * delta_cmd) < 0
                            and abs(turned) > max(20.0, abs(delta_cmd) * 0.5)
                        ):
                            rotate_done = True
                    else:
                        _, goal_heading = local_rotate_task
                        err_angle = angle_error_deg(robot_angle, goal_heading)
                        motor_info = f"align 0→1 err={err_angle:.1f}°"
                        if abs(err_angle) <= ALIGN_ANGLE_TOLERANCE:
                            rotate_done = True

                    heading_len_cm = 28.0
                    hx = rx + heading_len_cm * math.cos(math.radians(goal_heading))
                    hy = ry + heading_len_cm * math.sin(math.radians(goal_heading))
                    heading_pix = cv2.perspectiveTransform(
                        np.array([[[rx, ry]], [[hx, hy]]], dtype=np.float32),
                        H_inv,
                    )
                    cv2.arrowedLine(
                        frame,
                        tuple(heading_pix[0][0].astype(int)),
                        tuple(heading_pix[1][0].astype(int)),
                        (255, 0, 255), 2, tipLength=0.25,
                    )
                    if 0 in marker_world and 1 in marker_world:
                        p0 = marker_world[0]
                        p1 = marker_world[1]
                        m01_pix = cv2.perspectiveTransform(
                            np.array([[[p0[0], p0[1]]], [[p1[0], p1[1]]]], dtype=np.float32),
                            H_inv,
                        )
                        cv2.line(
                            frame,
                            tuple(m01_pix[0][0].astype(int)),
                            tuple(m01_pix[1][0].astype(int)),
                            (0, 255, 255), 2,
                        )

                    if local_rotate_anchor is not None:
                        ax, ay = local_rotate_anchor
                        anchor_pix = cv2.perspectiveTransform(
                            np.array([[[ax, ay]]], dtype=np.float32), H_inv,
                        )[0][0]
                        cv2.circle(frame, tuple(anchor_pix.astype(int)), 6, (255, 128, 0), 2)

                    if rotate_done:
                        print(f"[DONE] 방향 정렬 완료 ({motor_info})")
                        last_tx_ok = send_motor(motor_ser, 0.0, 0.0, 0.0)
                        motor_info = "aligned"
                        last_cmd = (0.0, 0.0, 0.0)
                        # 회전이 자동집기 사전 단계였다면 곧장 집기 시퀀스로 전환
                        with state_lock:
                            pick_after_rotate = (
                                auto_pick_pending_class is not None
                                and auto_pick_phase == "idle"
                            )
                            if pick_after_rotate:
                                auto_pick_phase = "ready"
                                voice_status = f"{auto_pick_pending_class} 집기 시작"
                            else:
                                voice_status = "회전 완료"
                            target_heading_deg = None
                            rotate_anchor_pos = None
                            rotate_task = None
                            body_move_target = None
                        rotate_prev_angle = None
                        rotate_cumulative = 0.0
                        rotate_task_ref = None
                    else:
                        omega = OMEGA_SIGN * err_angle * OMEGA_GAIN
                        if abs(err_angle) < 12.0:
                            omega *= abs(err_angle) / 12.0
                        omega = max(-MAX_OMEGA, min(MAX_OMEGA, omega))
                        # 정지마찰 극복: 회전 잔여 각도가 허용오차보다 크면
                        # 작은 omega 명령이 모터에 묻혀 안 도는 문제 방지.
                        if (
                            abs(err_angle) > ALIGN_ANGLE_TOLERANCE
                            and 0 < abs(omega) < ROTATE_MIN_OMEGA
                        ):
                            omega = math.copysign(ROTATE_MIN_OMEGA, omega)

                        vx = vy = 0.0
                        if local_rotate_anchor is not None:
                            ax, ay = local_rotate_anchor
                            pos_err_x = ax - rx
                            pos_err_y = ay - ry
                            pos_dist = math.hypot(pos_err_x, pos_err_y)
                            if pos_dist > ROTATE_POS_TOLERANCE_CM:
                                vwx = pos_err_x * ROTATE_HOLD_GAIN * SPEED_SCALER
                                vwy = pos_err_y * ROTATE_HOLD_GAIN * SPEED_SCALER
                                vx, vy = world_to_robot_vel(vwx, vwy, robot_angle)
                                lin = math.hypot(vx, vy)
                                if lin > ROTATE_MAX_VEL:
                                    vx = vx / lin * ROTATE_MAX_VEL
                                    vy = vy / lin * ROTATE_MAX_VEL
                                if pos_dist > 5.0:
                                    omega *= 0.5

                        cmd = (round(vx, 3), round(vy, 3), round(omega, 3))
                        now = time.time()
                        if cmd != last_cmd or (now - last_motor_send) >= MOTOR_SEND_INTERVAL:
                            last_tx_ok = send_motor(motor_ser, vx, vy, omega)
                            if last_tx_ok:
                                print(f"CMD >> {vx:.3f},{vy:.3f},{omega:.3f}")
                            last_cmd = cmd
                            last_motor_send = now

                elif local_body_move is not None:
                    fwd_cm, left_cm, sx, sy, sa = local_body_move
                    traveled_fwd, traveled_left = body_move_progress(rx, ry, sx, sy, sa)
                    rem_fwd = fwd_cm - traveled_fwd
                    rem_left = left_cm - traveled_left
                    dist_rem = math.hypot(rem_fwd, rem_left)

                    ctrl = target_control_params(local_planned_dist)
                    arrival_dist = ctrl["arrival_dist"]
                    min_cmd_speed = ctrl["min_cmd_speed"]
                    slowdown_dist = ctrl["slowdown_dist"]

                    # 정체 감지: 거리 진전이 없으면 강제 도착
                    now_ts = time.time()
                    stagnation_triggered = False
                    if last_body_move_ref != local_body_move:
                        body_move_min_dist = dist_rem
                        body_move_min_dist_time = now_ts
                        last_body_move_ref = local_body_move
                    elif body_move_min_dist is None or dist_rem < body_move_min_dist - 1.0:
                        body_move_min_dist = dist_rem
                        body_move_min_dist_time = now_ts
                    elif now_ts - body_move_min_dist_time > STAGNATION_TIMEOUT:
                        stagnation_triggered = True

                    H_inv = np.linalg.inv(H_nav)
                    end_ox, end_oy = robot_frame_offset_to_world(fwd_cm, left_cm, sa)
                    end_pix = cv2.perspectiveTransform(
                        np.array([[[sx + end_ox, sy + end_oy]]], dtype=np.float32),
                        H_inv,
                    )[0][0]
                    cv2.line(
                        frame,
                        tuple(robot_pix.astype(int)),
                        tuple(end_pix.astype(int)),
                        (0, 200, 255), 2,
                    )
                    cv2.circle(frame, tuple(end_pix.astype(int)), 7, (0, 165, 255), -1)

                    if stagnation_triggered:
                        print(
                            f"[DONE] 정체 감지 — 강제 도착 (남은 {dist_rem:.1f}cm, "
                            f"{STAGNATION_TIMEOUT:.1f}s 동안 진전 없음)"
                        )
                        last_tx_ok = send_motor(motor_ser, 0.0, 0.0, 0.0)
                        motor_info = "stagnated"
                        last_cmd = (0.0, 0.0, 0.0)
                        with state_lock:
                            body_move_target = None
                            target_planned_dist = None
                            voice_status = "도착 완료 (정체)"
                        body_move_min_dist = None
                        last_body_move_ref = None
                    elif dist_rem <= arrival_dist:
                        print(f"[DONE] 로봇 기준 이동 완료 (남은 {dist_rem:.1f}cm)")
                        last_tx_ok = send_motor(motor_ser, 0.0, 0.0, 0.0)
                        motor_info = "arrived"
                        last_cmd = (0.0, 0.0, 0.0)
                        with state_lock:
                            body_move_target = None
                            target_planned_dist = None
                            voice_status = "도착 완료"
                    else:
                        scale = min(1.0, dist_rem / max(slowdown_dist, 1.0))
                        vwx = (rem_fwd * math.cos(math.radians(sa)) + rem_left * math.sin(math.radians(sa)))
                        vwy = (rem_fwd * math.sin(math.radians(sa)) - rem_left * math.cos(math.radians(sa)))
                        vwx *= P_GAIN * SPEED_SCALER * scale
                        vwy *= P_GAIN * SPEED_SCALER * scale
                        vx, vy = world_to_robot_vel(vwx, vwy, robot_angle)
                        if math.hypot(vx, vy) > MAX_VEL:
                            s = MAX_VEL / math.hypot(vx, vy)
                            vx, vy = vx * s, vy * s
                        vx *= obstacle_brake
                        vy *= obstacle_brake
                        speed = math.hypot(vx, vy)
                        if obstacle_brake <= 0.001:
                            cmd = (0.0, 0.0, 0.0)
                            motor_info = (
                                f"OBSTACLE STOP {nearest_obstacle_dist:.0f}cm "
                                f"({nearest_obstacle['cls'] if nearest_obstacle else '-'})"
                            )
                            now = time.time()
                            if cmd != last_cmd or (now - last_motor_send) >= MOTOR_SEND_INTERVAL:
                                last_tx_ok = send_motor(motor_ser, 0.0, 0.0, 0.0)
                                last_cmd = cmd
                                last_motor_send = now
                        elif speed < min_cmd_speed:
                            print(f"[DONE] 로봇 기준 이동 완료 (저속, d={dist_rem:.1f}cm)")
                            last_tx_ok = send_motor(motor_ser, 0.0, 0.0, 0.0)
                            motor_info = "arrived"
                            last_cmd = (0.0, 0.0, 0.0)
                            with state_lock:
                                body_move_target = None
                                target_planned_dist = None
                                voice_status = "도착 완료"
                        else:
                            cmd = (round(vx, 3), round(vy, 3), 0.0)
                            motor_info = f"body d={dist_rem:.0f}cm vf={rem_fwd:.0f} vl={rem_left:.0f}"
                            now = time.time()
                            if cmd != last_cmd or (now - last_motor_send) >= MOTOR_SEND_INTERVAL:
                                last_tx_ok = send_motor(motor_ser, vx, vy, 0.0)
                                if last_tx_ok:
                                    print(f"CMD >> {vx:.3f},{vy:.3f},0")
                                last_cmd = cmd
                                last_motor_send = now

                elif local_target is not None:
                    ctrl = target_control_params(
                        local_planned_dist, local_go_marker, local_target_class,
                    )
                    arrival_dist = ctrl["arrival_dist"]
                    deadzone_cm = ctrl["deadzone_cm"]
                    min_cmd_speed = ctrl["min_cmd_speed"]
                    slowdown_dist = ctrl["slowdown_dist"]

                    err_x = local_target[0] - rx
                    err_y = local_target[1] - ry
                    dist = math.hypot(err_x, err_y)

                    dist_to_marker = None
                    if local_go_marker is not None:
                        mp = local_marker_world.get(local_go_marker)
                        if mp is not None:
                            dist_to_marker = math.hypot(rx - mp[0], ry - mp[1])

                    # 물체(YOLO) 추적 시: 매 프레임 가장 가까운 같은 클래스까지의 거리
                    dist_to_object = None
                    object_world_now = None
                    if local_target_class is not None:
                        for obj in local_objects_for_avoid:
                            if obj["cls"] != local_target_class:
                                continue
                            if obj["world"] is None:
                                continue
                            d = math.hypot(rx - obj["world"][0], ry - obj["world"][1])
                            if dist_to_object is None or d < dist_to_object:
                                dist_to_object = d
                                object_world_now = obj["world"]

                    H_inv = np.linalg.inv(H_nav)
                    target_pix = cv2.perspectiveTransform(
                        np.array([[[local_target[0], local_target[1]]]], dtype=np.float32),
                        H_inv,
                    )[0][0]
                    cv2.line(
                        frame,
                        tuple(robot_pix.astype(int)),
                        tuple(target_pix.astype(int)),
                        (255, 255, 0), 2,
                    )
                    cv2.circle(frame, tuple(target_pix.astype(int)), 8, (0, 0, 255), -1)
                    px_per_cm = max(
                        1.0,
                        math.hypot(
                            target_pix[0] - robot_pix[0],
                            target_pix[1] - robot_pix[1],
                        ) / max(dist, 1.0),
                    )
                    cv2.circle(
                        frame,
                        tuple(target_pix.astype(int)),
                        int(arrival_dist * px_per_cm),
                        (0, 255, 255), 1,
                    )
                    if local_go_marker is not None and dist_to_marker is not None:
                        mp = local_marker_world[local_go_marker]
                        marker_pix = cv2.perspectiveTransform(
                            np.array([[[mp[0], mp[1]]]], dtype=np.float32),
                            H_inv,
                        )[0][0]
                        cv2.circle(
                            frame,
                            tuple(marker_pix.astype(int)),
                            int(MARKER_NEAR_RADIUS * px_per_cm),
                            (0, 200, 255), 2,
                        )
                        motor_info = (
                            f"near M{local_go_marker} "
                            f"{dist_to_marker:.0f}/{MARKER_NEAR_RADIUS:.0f}cm"
                        )

                    if local_target_class is not None and object_world_now is not None:
                        obj_pix = cv2.perspectiveTransform(
                            np.array(
                                [[[object_world_now[0], object_world_now[1]]]],
                                dtype=np.float32,
                            ),
                            H_inv,
                        )[0][0]
                        cv2.circle(
                            frame,
                            tuple(obj_pix.astype(int)),
                            int(OBJECT_NEAR_RADIUS * px_per_cm),
                            (0, 200, 255), 2,
                        )
                        motor_info = (
                            f"near {local_target_class} "
                            f"{dist_to_object:.0f}/{OBJECT_NEAR_RADIUS:.0f}cm"
                        )

                    marker_near = (
                        dist_to_marker is not None
                        and dist_to_marker <= MARKER_NEAR_RADIUS
                    )
                    object_near = (
                        dist_to_object is not None
                        and dist_to_object <= OBJECT_NEAR_RADIUS
                    )
                    if dist <= arrival_dist or marker_near or object_near:
                        if object_near:
                            done_msg = (
                                f"[DONE] {local_target_class} 근처 도착 "
                                f"(물체 {dist_to_object:.1f}cm)"
                            )
                        elif marker_near:
                            nice = MARKER_PRIMARY_NAMES.get(local_go_marker, f"{local_go_marker}번")
                            done_msg = (
                                f"[DONE] {nice}({local_go_marker}번) 근처 도착 "
                                f"(마커 {dist_to_marker:.1f}cm)"
                            )
                        else:
                            done_msg = f"[DONE] 도착 (d={dist:.1f}cm)"
                        print(done_msg)
                        last_tx_ok = send_motor(motor_ser, 0.0, 0.0, 0.0)
                        motor_info = "arrived"
                        last_cmd = (0.0, 0.0, 0.0)

                        # PICK_OBJECT는 별도 경로(제자리 회전 → ready)로 처리되므로
                        # 여기 도착 트리거에서는 집기 시퀀스를 시작하지 않음.
                        with state_lock:
                            target_pos = None
                            target_planned_dist = None
                            target_heading_deg = None
                            body_move_target = None
                            go_marker_id = None
                            target_object_class = None
                            voice_status = "도착 완료"
                    else:
                        err_x = err_x if abs(err_x) > deadzone_cm else 0
                        err_y = err_y if abs(err_y) > deadzone_cm else 0

                        if err_x == 0 and err_y == 0:
                            print(f"[DONE] 도착 (데드존, d={dist:.1f}cm)")
                            last_tx_ok = send_motor(motor_ser, 0.0, 0.0, 0.0)
                            motor_info = "arrived"
                            last_cmd = (0.0, 0.0, 0.0)
                            with state_lock:
                                target_pos = None
                                target_planned_dist = None
                                target_heading_deg = None
                                body_move_target = None
                                go_marker_id = None
                                voice_status = "도착 완료"
                        else:
                            vwx = err_x * P_GAIN * SPEED_SCALER
                            vwy = err_y * P_GAIN * SPEED_SCALER

                            if dist < slowdown_dist:
                                scale = max(0.0, dist / slowdown_dist)
                                vwx *= scale
                                vwy *= scale

                            theta_rad = math.radians(-robot_angle)
                            vx = vwx * math.cos(theta_rad) - vwy * math.sin(theta_rad)
                            vy = vwx * math.sin(theta_rad) + vwy * math.cos(theta_rad)
                            vx, vy = vx, -vy
                            omega = 0.0

                            vx *= obstacle_brake
                            vy *= obstacle_brake

                            if obstacle_brake <= 0.001:
                                cmd = (0.0, 0.0, 0.0)
                                motor_info = (
                                    f"OBSTACLE STOP {nearest_obstacle_dist:.0f}cm "
                                    f"({nearest_obstacle['cls'] if nearest_obstacle else '-'})"
                                )
                                now = time.time()
                                if cmd != last_cmd or (now - last_motor_send) >= MOTOR_SEND_INTERVAL:
                                    last_tx_ok = send_motor(motor_ser, 0.0, 0.0, 0.0)
                                    last_cmd = cmd
                                    last_motor_send = now
                                speed = 0.0
                            else:
                                speed = math.hypot(vx, vy)
                            if obstacle_brake > 0.001 and speed < min_cmd_speed:
                                print(f"[DONE] 도착 (저속, d={dist:.1f}cm)")
                                last_tx_ok = send_motor(motor_ser, 0.0, 0.0, 0.0)
                                motor_info = "arrived"
                                last_cmd = (0.0, 0.0, 0.0)
                                with state_lock:
                                    target_pos = None
                                    target_planned_dist = None
                                    target_heading_deg = None
                                    body_move_target = None
                                    go_marker_id = None
                                    target_object_class = None
                                    voice_status = "도착 완료"
                            elif obstacle_brake > 0.001:
                                if speed > MAX_VEL:
                                    vx, vy = vx / speed * MAX_VEL, vy / speed * MAX_VEL

                                cmd = (round(vx, 3), round(vy, 3), round(omega, 3))
                                if obstacle_brake < 0.999:
                                    motor_info = (
                                        f"slow x{obstacle_brake:.2f} d={dist:.0f}cm "
                                        f"obs={nearest_obstacle_dist:.0f}cm"
                                    )
                                else:
                                    motor_info = f"vx={vx:.2f} vy={vy:.2f} d={dist:.0f}cm"
                                now = time.time()
                                if cmd != last_cmd or (now - last_motor_send) >= MOTOR_SEND_INTERVAL:
                                    last_tx_ok = send_motor(motor_ser, vx, vy, omega)
                                    if last_tx_ok:
                                        print(f"CMD >> {vx:.3f},{vy:.3f},{omega:.3f}")
                                    last_cmd = cmd
                                    last_motor_send = now
                else:
                    motor_info = "no target"

                tx_color = (0, 255, 0) if last_tx_ok else (0, 0, 255)
                cv2.putText(
                    frame, f"Motor: {motor_info}",
                    (20, h - 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, tx_color, 2,
                )
            else:
                # 로봇 마커 미검출인데 활성 명령이 있으면 알림 (모터 명령이 전혀 안 나감)
                with state_lock:
                    has_active_cmd = (
                        target_pos is not None
                        or body_move_target is not None
                        or rotate_task is not None
                    )
                if has_active_cmd:
                    _now = time.time()
                    if _now - last_no_robot_warn_time > 1.5:
                        if ROBOT_ID not in marker_data:
                            reason = f"로봇 마커 ID={ROBOT_ID} 미검출"
                        else:
                            reason = "필드 4코너 마커(0~3) 미검출 — homography 없음"
                        print(f"[NO TX] {reason} — 명령은 살아있지만 모터 신호 안 나감")
                        last_no_robot_warn_time = _now

            aruco.drawDetectedMarkers(frame, corners, ids)

        if ENABLE_STT:
            with state_lock:
                level = mic_level
                thresh = mic_threshold_display
            bar_x, bar_y, bar_w, bar_h = 20, h - 118, 220, 14
            bar_max = max(thresh * 2.5, MIN_SPEECH_PEAK, 8000.0)
            fill_w = int(bar_w * min(1.0, level / bar_max))
            thresh_x = bar_x + int(bar_w * min(1.0, thresh / bar_max))
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
            bar_color = (0, 255, 0) if level > thresh else (100, 200, 255)
            if fill_w > 0:
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1)
            cv2.line(frame, (thresh_x, bar_y - 2), (thresh_x, bar_y + bar_h + 2), (0, 255, 255), 2)
            monitor_label = "스피커 ON" if ENABLE_AUDIO_MONITOR else "스피커 OFF"
            cv2.putText(
                frame,
                f"Mic [{monitor_label}] {level:.0f}  (노란선=인식 기준 {thresh:.0f})",
                (bar_x, bar_y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1,
            )

        ui_frame_wh = (w, h)
        flash = manip_flash_cmd if time.time() < manip_flash_until else None
        if flash is None:
            manip_flash_cmd = None
        draw_manip_ui(frame, flash_cmd=flash)

        cv2.imshow("Mecanum Control", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("m") and ENABLE_STT and mic_ser:
            mic_muted_by_user = not mic_muted_by_user
            stt_paused = mic_muted_by_user
            if mic_muted_by_user:
                voice_status = "STT 음소거 (m) — 모니터는 계속"
                print("[STT] STT 음소거 (마이크/스피커 모니터는 유지)")
            else:
                voice_status = "음성 명령 대기 (m=STT 음소거)"
                print("[STT] STT 다시 활성")
        if key == ord("f"):
            # 머리 방향(비전) 토글 — 진행 중 명령은 멈추고 새 방향 기준으로 다시 받음
            ROBOT_MARKER_TOP = "tail" if ROBOT_MARKER_TOP == "head" else "head"
            clear_motion_targets(f"머리={ROBOT_MARKER_TOP} 적용")
            send_motor(motor_ser, 0.0, 0.0, 0.0)
            print(
                f"[FLIP] 머리 방향 토글 → ROBOT_MARKER_TOP={ROBOT_MARKER_TOP} "
                f"({'마커 윗변=머리' if ROBOT_MARKER_TOP == 'head' else '마커 윗변=엉덩이'})"
            )
        if key == ord("r"):
            # 모터 구동 방향 토글 — 휠이 비전의 머리 방향과 반대로 도는 경우.
            # 마커는 맞는데 "앞으로" 명령이 뒤로 가면 이걸 토글.
            MOTOR_DRIVE_INVERT = not MOTOR_DRIVE_INVERT
            clear_motion_targets(f"모터반전={'ON' if MOTOR_DRIVE_INVERT else 'OFF'}")
            send_motor(motor_ser, 0.0, 0.0, 0.0)
            print(
                f"[FLIP] 모터 구동 반전 → MOTOR_DRIVE_INVERT="
                f"{'ON (vx,vy 반전)' if MOTOR_DRIVE_INVERT else 'OFF (정방향)'}"
            )

    stop_event.set()
    send_motor(motor_ser, 0.0, 0.0, 0.0)
    cap.release()
    cv2.destroyAllWindows()
    motor_ser.close()
    if mic_ser:
        set_mic_audio(mic_ser, False)
        mic_ser.close()
    print("종료")


if __name__ == "__main__":
    main()
