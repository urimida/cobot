import os
import re
import difflib
import pyaudio
import numpy as np
import time
import serial
from faster_whisper import WhisperModel

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# --- Serial 통신 설정 ---
SERIAL_PORT = "COM10"   # 포트 번호 확인
BAUD_RATE = 460800

# --- 오디오 설정 (ESP32와 정확히 일치) ---
RATE = 16000
CHUNK = 512
FORMAT = pyaudio.paInt16
CHANNELS = 1
SILENCE_DURATION = 1.2
MIN_AUDIO_SECONDS = 0.45
MAX_AUDIO_SECONDS = 4.0

# --- Whisper 모델 설정 ---
# small: 다운로드·로딩 가벼움(~500MB). medium은 더 느리고 큼(~1.5GB).
# 명령 정확도는 hotwords + 키워드 매칭으로 보완.
MODEL_SIZE = os.environ.get("STT_MODEL_SIZE", "small")
# int8_float16은 GPU 전용. CPU에서는 int8 사용.
COMPUTE_TYPE = os.environ.get("STT_COMPUTE_TYPE", "int8")

COMMAND_PROMPT = (
    "앞으로 가. 뒤로 가. 왼쪽으로 가. 오른쪽으로 가. "
    "멈춰. 정지. 전진. 후진. 좌회전. 우회전."
)
COMMAND_HOTWORDS = (
    "앞으로가, 뒤로가, 왼쪽으로가, 오른쪽으로가, "
    "멈춰, 정지, 전진, 후진, 좌회전, 우회전"
)

print(f"[명령 인식] {MODEL_SIZE} 로딩 (compute_type={COMPUTE_TYPE})...")
model = WhisperModel(MODEL_SIZE, device="cpu", compute_type=COMPUTE_TYPE)
print("모델 준비 완료. (최초 1회만 다운로드, 이후는 캐시 사용)\n")


def normalize_text(text: str) -> str:
    t = text.strip()
    t = t.replace(" ", "")
    t = re.sub(r"[^가-힣a-zA-Z0-9]", "", t)
    return t


def prepare_audio_for_stt(audio_np: np.ndarray) -> np.ndarray:
    """ESP32 마이크 입력 레벨을 Whisper에 맞게 정규화합니다."""
    audio = audio_np.astype(np.float32) / 32768.0
    peak = float(np.max(np.abs(audio)))
    if peak > 1e-5:
        audio = audio * (0.95 / peak)
    return audio


def transcribe_speech(audio_normalized: np.ndarray) -> str:
    segments, _ = model.transcribe(
        audio_normalized,
        language="ko",
        task="transcribe",
        beam_size=15,
        best_of=8,
        patience=2.0,
        temperature=0.0,
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.45,
        condition_on_previous_text=False,
        vad_filter=False,
        initial_prompt=COMMAND_PROMPT,
        hotwords=COMMAND_HOTWORDS,
    )
    return "".join(segment.text for segment in segments).strip()


# 긴 키워드·회전 명령을 먼저 검사 (왼쪽/오른쪽 이동과 혼동 방지)
COMMAND_RULES = [
    ("TURN_RIGHT", ["오른쪽으로회전해", "오른쪽으로회전", "오른쪽회전", "우회전"]),
    ("TURN_LEFT", ["왼쪽으로회전해", "왼쪽으로회전", "왼쪽회전", "좌회전"]),
    ("FORWARD", ["앞으로가", "앞으로간다", "앞으로갑니다", "앞으로가요", "앞으로", "전진"]),
    ("BACKWARD", ["뒤로가", "뒤로간다", "뒤로갑니다", "뒤로", "후진"]),
    ("LEFT", ["왼쪽으로가", "왼쪽으로", "왼쪽"]),
    ("RIGHT", ["오른쪽으로가", "오른쪽으로", "오른쪽"]),
    ("STOP", ["멈춰", "멈춰라", "멈추세요", "정지", "스톱", "멈춤", "스탑"]),
]


def match_command(text: str) -> str | None:
    t = normalize_text(text)
    if not t:
        return None

    for cmd, keywords in COMMAND_RULES:
        for keyword in sorted(keywords, key=len, reverse=True):
            if keyword in t:
                return cmd

    best_cmd = None
    best_score = 0.0

    for cmd, keywords in COMMAND_RULES:
        for keyword in keywords:
            score = difflib.SequenceMatcher(None, t, keyword).ratio()
            if score > best_score:
                best_score = score
                best_cmd = cmd

    if best_score >= 0.55:
        return best_cmd
    return None


# --- STT 결과를 ESP32 명령으로 바꾸는 함수 ---
def map_text_to_command(text: str) -> str:
    matched = match_command(text)
    if matched:
        return f"CMD:{matched}\n"
    return "CMD:UNKNOWN\n"


# 1. Serial 포트 열기
try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
except Exception as e:
    print(f"시리얼 포트 연결 실패: {e}")
    exit()

# 2. PyAudio 스트림 열기 (스피커 출력 모니터링용)
p = pyaudio.PyAudio()
try:
    stream = p.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        output=True,
        frames_per_buffer=CHUNK
    )
except Exception as e:
    print(f"오디오 출력 장치를 열 수 없습니다: {e}")
    ser.close()
    exit()


# --- 시리얼 데이터 읽기 헬퍼 함수 ---
def read_esp32_audio(serial_port, chunk_bytes):
    """4바이트 헤더를 찾고 오디오 데이터를 읽어옵니다."""
    sync_buffer = bytearray(serial_port.read(4))

    # 혹시 4바이트가 안 읽히는 상황 방지
    if len(sync_buffer) < 4:
        return None

    while sync_buffer != b'\xaa\x55\xaa\x55':
        next_byte = serial_port.read(1)
        if len(next_byte) == 0:
            return None
        sync_buffer[:-1] = sync_buffer[1:]
        sync_buffer[-1] = next_byte[0]

    raw = serial_port.read(chunk_bytes)
    if len(raw) < chunk_bytes:
        return None

    return raw


# --- 주변 소음 자동 보정 로직 ---
print("=================================================")
print("초기 캘리브레이션을 진행합니다. 2초간 조용히 해주세요...")
ser.reset_input_buffer()

ambient_volumes = []
chunk_bytes_size = CHUNK * 2  # int16 이므로 2바이트

for _ in range(int(RATE / CHUNK * 2)):  # 약 2초
    raw_data = read_esp32_audio(ser, chunk_bytes_size)
    if raw_data is None:
        continue

    audio_data_float = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32)
    ambient_volumes.append(np.sqrt(np.mean(audio_data_float ** 2)))

if len(ambient_volumes) == 0:
    print("초기 캘리브레이션 실패: 오디오 데이터를 받지 못했습니다.")
    stream.stop_stream()
    stream.close()
    p.terminate()
    ser.close()
    exit()

base_noise = np.mean(ambient_volumes)
VOLUME_THRESHOLD = base_noise + 1000

print(f"보정 완료! (측정된 기본 소음: {base_noise:.1f} / 설정된 임계값: {VOLUME_THRESHOLD:.1f})")
print("=================================================\n")
print(f"[{SERIAL_PORT}] 마이크에 대고 말씀해 보세요. (종료: Ctrl+C)")

audio_buffer = []
is_recording = False
silence_start_time = None
speech_start_time = None


def run_stt_on_buffer(buffer_chunks: list) -> None:
    global audio_buffer

    if not buffer_chunks:
        return

    audio_np = np.concatenate(buffer_chunks)
    audio_duration = len(audio_np) / RATE

    if audio_duration < MIN_AUDIO_SECONDS:
        audio_buffer = []
        ser.reset_input_buffer()
        return

    audio_normalized = prepare_audio_for_stt(audio_np)
    result_text = transcribe_speech(audio_normalized)

    if result_text:
        cmd = map_text_to_command(result_text)
        print(f"[인식] {result_text}")
        print(f"[명령] {cmd.strip()}")
        if cmd.strip() != "CMD:UNKNOWN":
            ser.write(cmd.encode("utf-8"))
        else:
            print("[건너뜀] 알 수 없는 명령 — 전송하지 않음")

    audio_buffer = []
    ser.reset_input_buffer()


try:
    ser.reset_input_buffer()

    while True:
        # 버퍼가 너무 밀리면 버려서 지연 줄이기
        if ser.in_waiting > chunk_bytes_size * 4:
            ser.reset_input_buffer()
            continue

        raw_data = read_esp32_audio(ser, chunk_bytes_size)
        if raw_data is None:
            continue

        # 스피커 모니터링
        stream.write(raw_data, exception_on_underflow=False)

        # 볼륨 계산
        audio_data = np.frombuffer(raw_data, dtype=np.int16)
        audio_data_float = audio_data.astype(np.float32)
        volume = np.sqrt(np.mean(audio_data_float ** 2))

        # 음성 감지 시작
        if volume > VOLUME_THRESHOLD:
            if not is_recording:
                print("\n[녹음 중...] 듣고 있습니다...        ", end="\r")
                is_recording = True
                speech_start_time = time.time()

            silence_start_time = None
            audio_buffer.append(audio_data)

            if speech_start_time and (time.time() - speech_start_time > MAX_AUDIO_SECONDS):
                print("\n[변환 중...] 최대 길이에 도달하여 텍스트를 추출합니다...        ", end="\r")
                is_recording = False
                silence_start_time = None
                speech_start_time = None
                run_stt_on_buffer(audio_buffer)

        else:
            if is_recording:
                audio_buffer.append(audio_data)

                if silence_start_time is None:
                    silence_start_time = time.time()

                elif time.time() - silence_start_time > SILENCE_DURATION:
                    print("\n[변환 중...] 텍스트를 추출합니다...        ", end="\r")
                    is_recording = False
                    silence_start_time = None
                    speech_start_time = None
                    run_stt_on_buffer(audio_buffer)

except KeyboardInterrupt:
    print("\n\n테스트를 정상적으로 종료합니다.")

finally:
    stream.stop_stream()
    stream.close()
    p.terminate()
    ser.close()
    print("오디오 장치 및 시리얼 포트가 닫혔습니다.")