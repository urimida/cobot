import os
import re
import pyaudio
import numpy as np
import time
import serial
import threading
from serial import SerialException
from faster_whisper import WhisperModel

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# --- Serial 통신 설정 ---
SERIAL_PORT = "COM6"   # 마이크(송신기) ESP32 포트
BAUD_RATE = 460800

# --- 오디오 설정 (ESP32와 정확히 일치) ---
RATE = 16000
CHUNK = 512
FORMAT = pyaudio.paInt16
CHANNELS = 1

SILENCE_DURATION = 0.8
MIN_AUDIO_SECONDS = 0.45
MAX_AUDIO_SECONDS = 2.5

# --- 모터 제어 및 스레드 설정 ---
# 전역 상태: 현재 활성화된 모터 명령 (초기값: 정지)
current_command = "0.00,0.00,0.00,0.00\n"
is_running = True

def keep_alive_worker():
    """
    메카넘 휠의 commandTimeout(50ms)을 방지하기 위해, 
    현재 명령을 30ms 주기로 계속 시리얼로 전송하는 백그라운드 스레드
    """
    while is_running:
        try:
            if 'ser' in globals() and ser.is_open:
                ser.write(current_command.encode("utf-8"))
        except Exception:
            pass
        time.sleep(0.03)


# --- Whisper 모델 설정 ---
MODEL_SIZE = "small"
print(f"[{MODEL_SIZE}] 사이즈의 Faster-Whisper 모델을 로딩 중입니다...")
model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
print("모델 로딩 완료!\n")


def normalize_text(text: str) -> str:
    t = text.strip()
    t = t.replace(" ", "")
    t = re.sub(r"[^가-힣a-zA-Z0-9]", "", t)
    return t


def map_text_to_command(text: str) -> str:
    """음성 텍스트를 메카넘 휠 4륜 제어 Float (M1, M2, M3, M4)로 매핑"""
    t = normalize_text(text)

    if "정지" in t or "멈춰" in t or "스톱" in t or "멈춤" in t:
        return "0.00,0.00,0.00,0.00\n"

    elif "앞으로가" in t or "전진" in t or "앞으로" in t:
        return "1.00,1.00,1.00,1.00\n"

    elif "뒤로가" in t or "후진" in t or "뒤로" in t:
        return "-1.00,-1.00,-1.00,-1.00\n"

    elif "오른쪽으로회전" in t or "우회전" in t or "오른쪽회전" in t:
        # 우회전 (제자리 CW)
        return "1.00,-1.00,1.00,-1.00\n"

    elif "왼쪽으로회전" in t or "좌회전" in t or "왼쪽회전" in t:
        # 좌회전 (제자리 CCW)
        return "-1.00,1.00,-1.00,1.00\n"

    elif "왼쪽으로가" in t or "왼쪽으로" in t or "왼쪽" in t:
        # 좌이동 (크랩 주행)
        return "-1.00,1.00,1.00,-1.00\n"

    elif "오른쪽으로가" in t or "오른쪽으로" in t or "오른쪽" in t:
        # 우이동 (크랩 주행)
        return "1.00,-1.00,-1.00,1.00\n"

    else:
        # 매핑되지 않은 단어는 안전을 위해 정지 명령 반환
        return "0.00,0.00,0.00,0.00\n"


# 1. Serial 포트 열기
try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
except Exception as e:
    print(f"시리얼 포트 연결 실패: {e}")
    raise SystemExit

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
    raise SystemExit

# 3. 데이터 송신 백그라운드 스레드 시작
keep_alive_thread = threading.Thread(target=keep_alive_worker, daemon=True)
keep_alive_thread.start()


def read_esp32_audio(serial_port, chunk_bytes):
    """4바이트 헤더를 찾고 오디오 데이터를 읽어옵니다."""
    sync_buffer = bytearray(serial_port.read(4))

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


# --- 초기 캘리브레이션 ---
print("=================================================")
print("초기 캘리브레이션을 진행합니다. 2초간 조용히 해주세요...")
ser.reset_input_buffer()

ambient_volumes = []
chunk_bytes_size = CHUNK * 2

for _ in range(int(RATE / CHUNK * 2)):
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
    raise SystemExit

base_noise = np.mean(ambient_volumes)
VOLUME_THRESHOLD = base_noise + 1300

print(f"보정 완료! (측정된 기본 소음: {base_noise:.1f} / 설정된 임계값: {VOLUME_THRESHOLD:.1f})")
print("=================================================\n")
print(f"[{SERIAL_PORT}] 마이크에 대고 말씀해 보세요. (종료: Ctrl+C)")

audio_buffer = []
is_recording = False
silence_start_time = None
speech_start_time = None

try:
    ser.reset_input_buffer()

    while True:
        if ser.in_waiting > chunk_bytes_size * 4:
            ser.reset_input_buffer()
            continue

        raw_data = read_esp32_audio(ser, chunk_bytes_size)
        if raw_data is None:
            continue

        # ★ 스피커 모니터링 유지: 이 부분 덕분에 마이크 입력이 PC 스피커로 출력됨
        stream.write(raw_data, exception_on_underflow=False)

        audio_data = np.frombuffer(raw_data, dtype=np.int16)
        audio_data_float = audio_data.astype(np.float32)
        volume = np.sqrt(np.mean(audio_data_float ** 2))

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

                audio_np = np.concatenate(audio_buffer)
                audio_duration = len(audio_np) / RATE

                if audio_duration >= MIN_AUDIO_SECONDS:
                    audio_normalized = audio_np.astype(np.float32) / 32768.0

                    segments, info = model.transcribe(
                        audio_normalized,
                        beam_size=1,
                        best_of=1,
                        language="ko",
                        task="transcribe",
                        vad_filter=True,
                        condition_on_previous_text=False,
                        temperature=0.0
                    )

                    result_text = "".join([segment.text for segment in segments]).strip()

                    if result_text:
                        # 인식된 명령으로 current_command 업데이트 (스레드가 이 값을 전송함)
                        current_command = map_text_to_command(result_text)
                        print(f"[최종 인식] : {result_text}")
                        print(f"[적용 명령] : {current_command.strip()}")

                audio_buffer = []
                ser.reset_input_buffer()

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

                    if len(audio_buffer) == 0:
                        continue

                    audio_np = np.concatenate(audio_buffer)
                    audio_duration = len(audio_np) / RATE

                    if audio_duration < MIN_AUDIO_SECONDS:
                        audio_buffer = []
                        ser.reset_input_buffer()
                        continue

                    audio_normalized = audio_np.astype(np.float32) / 32768.0

                    segments, info = model.transcribe(
                        audio_normalized,
                        beam_size=1,
                        best_of=1,
                        language="ko",
                        task="transcribe",
                        vad_filter=True,
                        condition_on_previous_text=False,
                        temperature=0.0
                    )

                    result_text = "".join([segment.text for segment in segments]).strip()

                    if result_text:
                        # 인식된 명령으로 current_command 업데이트 (스레드가 이 값을 전송함)
                        current_command = map_text_to_command(result_text)
                        print(f"[최종 인식] : {result_text}")
                        print(f"[적용 명령] : {current_command.strip()}")

                    audio_buffer = []
                    ser.reset_input_buffer()

except KeyboardInterrupt:
    print("\n\n테스트를 정상적으로 종료합니다.")
    # 종료 시 모터 정지 명령 전송
    current_command = "0.00,0.00,0.00,0.00\n"
    time.sleep(0.1)
    is_running = False

except SerialException as e:
    print(f"\n시리얼 통신 오류로 종료합니다: {e}")
    is_running = False
    print("Arduino Serial Monitor나 다른 프로그램이 같은 COM 포트를 열고 있는지 확인해 주세요.")

finally:
    is_running = False
    try:
        stream.stop_stream()
        stream.close()
    except Exception:
        pass

    try:
        p.terminate()
    except Exception:
        pass

    try:
        ser.close()
    except Exception:
        pass

    print("오디오 장치 및 시리얼 포트가 닫혔습니다.")