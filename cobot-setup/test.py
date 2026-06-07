import serial
import wave
import time
import numpy as np
from pathlib import Path

# =========================
# 설정
# =========================
SERIAL_PORT = "COM10"      # 현재 로그 기준 COM10
BAUD_RATE = 460800         # Arduino Serial.begin()과 동일해야 함

RATE = 16000               # 오디오 샘플레이트
CHUNK = 512                # Arduino CHUNK_SIZE와 동일
CHANNELS = 1
SAMPLE_WIDTH = 2           # int16 = 2 bytes

RECORD_SECONDS = 5         # 녹음 시간
OUTPUT_WAV = "esp32_inmp441_test.wav"

SYNC_HEADER = b"\xaa\x55\xaa\x55"


def find_sync_and_read_audio(ser, chunk_bytes):
    """
    ESP32가 보내는 데이터에서 4바이트 헤더를 찾고,
    그 뒤의 오디오 데이터 chunk_bytes만큼 읽어온다.
    """
    sync_buffer = bytearray(ser.read(4))

    if len(sync_buffer) < 4:
        return None

    while sync_buffer != SYNC_HEADER:
        next_byte = ser.read(1)
        if len(next_byte) == 0:
            return None

        sync_buffer[:-1] = sync_buffer[1:]
        sync_buffer[-1] = next_byte[0]

    raw = ser.read(chunk_bytes)

    if len(raw) < chunk_bytes:
        return None

    return raw


def main():
    output_path = Path(OUTPUT_WAV)
    chunk_bytes = CHUNK * SAMPLE_WIDTH
    total_chunks = int(RATE / CHUNK * RECORD_SECONDS)

    print("====================================")
    print("ESP32 INMP441 녹음 테스트")
    print(f"포트: {SERIAL_PORT}")
    print(f"보드레이트: {BAUD_RATE}")
    print(f"녹음 시간: {RECORD_SECONDS}초")
    print(f"저장 파일: {output_path.resolve()}")
    print("====================================")

    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    except Exception as e:
        print(f"시리얼 포트 연결 실패: {e}")
        return

    print("\n시리얼 버퍼 초기화 중...")
    time.sleep(1)
    ser.reset_input_buffer()

    frames = []
    rms_values = []
    max_values = []

    print("\n녹음 시작! 마이크에 대고 말해봐.")
    start_time = time.time()

    try:
        for i in range(total_chunks):
            raw_data = find_sync_and_read_audio(ser, chunk_bytes)

            if raw_data is None:
                print("오디오 데이터를 읽지 못했습니다. 다음 청크로 넘어갑니다.")
                continue

            frames.append(raw_data)

            audio = np.frombuffer(raw_data, dtype=np.int16)

            rms = float(np.sqrt(np.mean(audio.astype(np.float32) ** 2)))
            max_abs = int(np.max(np.abs(audio))) if len(audio) > 0 else 0

            rms_values.append(rms)
            max_values.append(max_abs)

            # 현재 입력 상태 표시
            print(
                f"\r진행: {i + 1}/{total_chunks} | "
                f"RMS: {rms:8.1f} | MAX: {max_abs:6d}",
                end=""
            )

    except KeyboardInterrupt:
        print("\n사용자가 녹음을 중단했습니다.")

    finally:
        ser.close()

    print("\n\n녹음 종료.")

    if len(frames) == 0:
        print("저장할 오디오 데이터가 없습니다.")
        return

    # WAV 파일 저장
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(RATE)
        wf.writeframes(b"".join(frames))

    avg_rms = float(np.mean(rms_values)) if rms_values else 0.0
    max_rms = float(np.max(rms_values)) if rms_values else 0.0
    max_peak = int(np.max(max_values)) if max_values else 0

    print("====================================")
    print("저장 완료")
    print(f"파일명: {output_path.resolve()}")
    print(f"평균 RMS: {avg_rms:.1f}")
    print(f"최대 RMS: {max_rms:.1f}")
    print(f"최대 피크: {max_peak}")
    print("====================================")

    if max_peak == 0:
        print("\n[진단] 오디오가 전부 0입니다.")
        print("배선, INMP441 전원, I2S 핀 번호, L/R 연결, Arduino I2S 설정을 확인해야 합니다.")
    elif max_peak < 100:
        print("\n[진단] 입력이 너무 작습니다.")
        print("Arduino 코드의 sample shift/gain 값을 조정해야 할 수 있습니다.")
    else:
        print("\n[진단] 일단 오디오 값은 들어오고 있습니다.")
        print("저장된 wav 파일을 재생해서 실제 음성이 들리는지 확인해보면 됩니다.")


if __name__ == "__main__":
    main()