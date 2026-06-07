import numpy as np
import cv2

# 1. 설정: 체스판 코너 개수 (가로, 세로)
CHECKERBOARD = (9, 6) 
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

objpoints = [] 
imgpoints = [] 

# 3D 좌표 준비
objp = np.zeros((1, CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[0,:,:2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)

# 카메라 켜기 
cap = cv2.VideoCapture(1)

print("--- 실시간 캡처 모드 ---")
print("1. 체스판을 카메라에 비추세요.")
print("2. 'Space'를 눌러 이미지를 저장하세요 (최소 10~20장 추천).")
print("3. 'Enter'를 누르면 계산을 시작합니다.")
print("4. 'ESC'를 누르면 종료합니다.")

count = 0
while True:
    ret, frame = cap.read()
    if not ret: break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # 화면에 체스판이 있는지 실시간 확인
    found, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

    display_frame = frame.copy()
    if found:
        cv2.drawChessboardCorners(display_frame, CHECKERBOARD, corners, found)
        cv2.putText(display_frame, "Ready to Capture!", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('Camera Calibration', display_frame)
    
    key = cv2.waitKey(1)
    if key == 27: # ESC
        break
    elif key == ord(' ') and found: # Space (저장)
        objpoints.append(objp)
        corners2 = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
        imgpoints.append(corners2)
        count += 1
        print(f"이미지 {count}장 캡처 완료!")
    elif key == 13: # Enter (계산 시작)
        if count >= 10:
            break
        else:
            print(f"최소 10장이 필요합니다. (현재: {count}장)")

# 2. 캘리브레이션 계산
if len(objpoints) > 0:
    print("\n보정 값 계산 중...")
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)
    
    print("\n[결과값]")
    print("Camera Matrix:\n", mtx)
    print("Distortion Coeff:\n", dist)
    
    # 결과 확인용 실시간 보정 화면 띄우기
    while True:
        ret, frame = cap.read()
        h, w = frame.shape[:2]
        new_mtx, _ = cv2.getOptimalNewCameraMatrix(mtx, dist, (w,h), 1, (w,h))
        dst = cv2.undistort(frame, mtx, dist, None, new_mtx)
        
        cv2.imshow('Before (Original)', frame)
        cv2.imshow('After (Undistorted)', dst)
        if cv2.waitKey(1) == 27: break

cap.release()
cv2.destroyAllWindows()