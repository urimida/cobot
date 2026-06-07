"""ArUco 클릭 이동 전용 — espnow-bridge.ino @ 115200

주의: 파일명을 click.py 로 두면 안 됩니다.
Whisper/huggingface 로딩 시 `import click` 과 충돌합니다.
"""
import os
import cv2
import cv2.aruco as aruco
import numpy as np
import math
import serial
import time

SERIAL_PORT = os.environ.get("SERIAL_PORT", "COM3")
BAUD_RATE = 115200
MOTOR_SEND_INTERVAL = 0.05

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
AREA_IDS = [0, 1, 2, 3]
ROBOT_ID = 4

ARRIVAL_DIST = float(os.environ.get("ARRIVAL_DIST", "15.0"))
SLOWDOWN_DIST = float(os.environ.get("SLOWDOWN_DIST", "30.0"))
DEADZONE_CM = float(os.environ.get("DEADZONE_CM", "6.0"))
MIN_CMD_SPEED = float(os.environ.get("MIN_CMD_SPEED", "0.10"))
P_GAIN = 1.5
SPEED_SCALER = 0.015
MAX_VEL = 0.5


def main():
    target_pos = None
    current_H = None
    last_motor_send = 0.0
    last_cmd = None
    ser = None

    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
        time.sleep(2)
        print(f"[OK] Serial {SERIAL_PORT} @ {BAUD_RATE}")
    except Exception as e:
        print(f"[FAIL] Serial: {e}")

    def mouse_callback(event, x, y, flags, param):
        nonlocal target_pos, current_H
        if event == cv2.EVENT_LBUTTONDOWN and current_H is not None:
            point = np.array([[[x, y]]], dtype=np.float32)
            target_pos = cv2.perspectiveTransform(point, current_H)[0][0]
            print(f"[CLICK] X={target_pos[0]:.1f}cm, Y={target_pos[1]:.1f}cm")

    def send_motor(vx, vy, omega):
        if ser is None:
            return
        cmd = f"{vx:.3f},{vy:.3f},{omega:.3f}\n"
        ser.write(cmd.encode())
        ser.flush()

    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    parameters = aruco.DetectorParameters()
    detector = aruco.ArucoDetector(dictionary, parameters)

    cap = cv2.VideoCapture(1)
    cv2.namedWindow("Mecanum Control")
    cv2.setMouseCallback("Mecanum Control", mouse_callback)

    print("--- robot_click.py + espnow-bridge.ino (115200) ---")
    print("  q: quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        new_mtx, _ = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (w, h), 1, (w, h))
        frame = cv2.undistort(frame, camera_matrix, dist_coeffs, None, new_mtx)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)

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

            if all(m_id in marker_data for m_id in AREA_IDS):
                width_cm = np.linalg.norm(marker_data[0]["tvec"] - marker_data[1]["tvec"]) * 100
                height_cm = np.linalg.norm(marker_data[0]["tvec"] - marker_data[3]["tvec"]) * 100

                src_pts = np.array([marker_data[m_id]["pixel"] for m_id in AREA_IDS], dtype=np.float32)
                dst_pts = np.array([
                    [0, 0],
                    [width_cm, 0],
                    [width_cm, height_cm],
                    [0, height_cm],
                ], dtype=np.float32)
                current_H, _ = cv2.findHomography(src_pts, dst_pts)

                cv2.polylines(frame, [src_pts.astype(int)], True, (0, 255, 255), 2)

                if ROBOT_ID in marker_data:
                    robot_pix = marker_data[ROBOT_ID]["pixel"]
                    robot_pt = cv2.perspectiveTransform(
                        np.array([[robot_pix]], dtype=np.float32), current_H
                    )[0][0]
                    rx, ry = robot_pt

                    c = marker_data[ROBOT_ID]["corners"]
                    front_pix = (c[0] + c[1]) / 2.0
                    rear_pix = (c[2] + c[3]) / 2.0
                    trans_pts = cv2.perspectiveTransform(
                        np.array([front_pix, rear_pix], dtype=np.float32).reshape(2, 1, 2), current_H
                    )
                    f_real, r_real = trans_pts[0][0], trans_pts[1][0]
                    robot_angle = math.degrees(math.atan2(
                        f_real[1] - r_real[1], f_real[0] - r_real[0]
                    ))

                    cv2.putText(
                        frame,
                        f"Robot: {rx:.1f}, {ry:.1f}cm | Angle: {robot_angle:.1f}deg",
                        (20, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                    )

                    if target_pos is not None:
                        err_x = target_pos[0] - rx
                        err_y = target_pos[1] - ry
                        dist = math.hypot(err_x, err_y)

                        H_inv = np.linalg.inv(current_H)
                        target_pix = cv2.perspectiveTransform(
                            np.array([[[target_pos[0], target_pos[1]]]], dtype=np.float32), H_inv
                        )[0][0]
                        cv2.line(
                            frame,
                            tuple(robot_pix.astype(int)),
                            tuple(target_pix.astype(int)),
                            (255, 255, 0), 2,
                        )

                        if dist <= ARRIVAL_DIST:
                            print(f"[DONE] arrived (d={dist:.1f}cm)")
                            send_motor(0.0, 0.0, 0.0)
                            target_pos = None
                            last_cmd = None
                        else:
                            err_x = err_x if abs(err_x) > DEADZONE_CM else 0
                            err_y = err_y if abs(err_y) > DEADZONE_CM else 0

                            if err_x == 0 and err_y == 0:
                                print(f"[DONE] arrived (deadzone, d={dist:.1f}cm)")
                                send_motor(0.0, 0.0, 0.0)
                                target_pos = None
                                last_cmd = None
                            else:
                                vwx = err_x * P_GAIN * SPEED_SCALER
                                vwy = err_y * P_GAIN * SPEED_SCALER

                                if dist < SLOWDOWN_DIST:
                                    scale = max(0.0, dist / SLOWDOWN_DIST)
                                    vwx *= scale
                                    vwy *= scale

                                theta_rad = math.radians(-robot_angle)
                                vx = vwx * math.cos(theta_rad) - vwy * math.sin(theta_rad)
                                vy = vwx * math.sin(theta_rad) + vwy * math.cos(theta_rad)
                                vx, vy = vx, -vy
                                omega = 0.0

                                speed = math.hypot(vx, vy)
                                if speed < MIN_CMD_SPEED:
                                    print(f"[DONE] arrived (slow, d={dist:.1f}cm)")
                                    send_motor(0.0, 0.0, 0.0)
                                    target_pos = None
                                    last_cmd = None
                                else:
                                    if speed > MAX_VEL:
                                        vx, vy = vx / speed * MAX_VEL, vy / speed * MAX_VEL

                                    cmd = (round(vx, 3), round(vy, 3), round(omega, 3))
                                    now = time.time()
                                    if cmd != last_cmd or (now - last_motor_send) >= MOTOR_SEND_INTERVAL:
                                        send_motor(vx, vy, omega)
                                        print(f"CMD >> {vx:.3f},{vy:.3f},{omega:.3f}")
                                        last_cmd = cmd
                                        last_motor_send = now

            aruco.drawDetectedMarkers(frame, corners, ids)

        cv2.imshow("Mecanum Control", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    send_motor(0.0, 0.0, 0.0)
    cap.release()
    cv2.destroyAllWindows()
    if ser:
        ser.close()


if __name__ == "__main__":
    main()
