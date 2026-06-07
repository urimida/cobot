"""ESP32 모터 브릿지 테스트 — espnow-bridge.ino @ 115200"""
import os
import serial
import time

PORT = os.environ.get("MOTOR_PORT", os.environ.get("SERIAL_PORT", "COM3"))
BAUD = 115200

print(f"Port: {PORT} @ {BAUD} (espnow-bridge.ino)")
print()

ser = serial.Serial(PORT, BAUD, timeout=0.1)
time.sleep(2)

try:
    for i in range(30):
        cmd = b"0.500,0.000,0.000\n"
        ser.write(cmd)
        ser.flush()
        print(f"[{i+1:02d}] {cmd.decode().strip()}")
        time.sleep(0.1)
    ser.write(b"0.000,0.000,0.000\n")
    ser.flush()
    print("[STOP]")
finally:
    ser.close()

print("\nSerial Monitor should show [TX] Vx:0.50...")
