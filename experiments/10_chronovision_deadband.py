
import cv2
import mediapipe as mp
import numpy as np
import math
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==========================================
# 1. LOAD AND CACHE VIDEO FRAMES
# ==========================================

video = cv2.VideoCapture(
    r"C:\Users\Biddu\Downloads\video.mp4"
)

frames = []

while True:
    ret, frame = video.read()

    if not ret:
        break

    frame = cv2.resize(frame, (640, 360))
    frames.append(frame)

video.release()

if not frames:
    raise RuntimeError("Could not load video.mp4")

total_frames = len(frames)

print("Loaded frames:", total_frames)

# ==========================================
# 2. CONFIGURE HAND DETECTION
# ==========================================

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = vision.HandLandmarker.create_from_options(
    options
)

# ==========================================
# 3. INITIALIZE VARIABLES
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    cap.release()
    detector.close()
    raise RuntimeError("Could not access webcam")

frame_index = 0
percentage = 0

min_distance = 0.1
max_distance = 1.8

start_time = time.perf_counter()
last_timestamp = -1

alpha = 0.15
deadband = 2

smoothed_distance = None

# ==========================================
# 4. REAL-TIME PROCESSING
# ==========================================

try:

    while True:

        ret, camera = cap.read()

        if not ret:
            print("Could not read webcam frame")
            break

        camera = cv2.flip(camera, 1)

        height, width = camera.shape[:2]

        rgb = cv2.cvtColor(
            camera, cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int(
            (time.perf_counter() - start_time) * 1000
        )

        timestamp = max(timestamp, last_timestamp + 1)
        last_timestamp = timestamp

        result = detector.detect_for_video(
            mp_image, timestamp
        )

        status = "PAUSED"

        # Reset smoothing when no hand is detected
        if not result.hand_landmarks:
            smoothed_distance = None

        # ======================================
        # 5. EXTRACT HAND LANDMARKS
        # ======================================

        for hand in result.hand_landmarks:

            points = []

            for landmark in hand:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                points.append((x, y))

            # Fingertip coordinates
            x1, y1 = points[4]
            x2, y2 = points[8]

            # Palm reference coordinates
            wx, wy = points[0]
            mx, my = points[9]

            # Calculate fingertip distance
            distance = math.hypot(
                x2 - x1, y2 - y1
            )

            # Calculate palm length
            palm_length = math.hypot(
                mx - wx, my - wy
            )

            # Normalize fingertip distance
            normalized_distance = (
                distance / max(palm_length, 1)
            )

            # Exponential smoothing
            if smoothed_distance is None:

                smoothed_distance = normalized_distance

            else:

                smoothed_distance = (
                    alpha * normalized_distance
                    + (1 - alpha) * smoothed_distance
                )

            # ==================================
            # 6. CONTROL VIDEO TIME
            # ==================================

            target_frame = int(np.interp(
                smoothed_distance,
                [min_distance, max_distance],
                [0, total_frames - 1]
            ))

            difference = abs(
                target_frame - frame_index
            )

            # Deadband filtering with endpoint correction
            if difference > deadband or (
                target_frame in (0, total_frames - 1)
                and difference > 0
            ):

                if target_frame > frame_index:
                    status = "FORWARD"

                else:
                    status = "REVERSE"

                frame_index = target_frame

            else:
                status = "FROZEN"

            # ==================================
            # 7. VISUALIZE GESTURE
            # ==================================

            cv2.circle(
                camera, (x1, y1), 10,
                (255, 0, 255), -1
            )

            cv2.circle(
                camera, (x2, y2), 10,
                (255, 0, 255), -1
            )

            cv2.line(
                camera, (x1, y1), (x2, y2),
                (255, 0, 255), 3
            )

            cv2.line(
                camera, (wx, wy), (mx, my),
                (0, 255, 0), 2
            )

            # Display raw distance
            cv2.putText(
                camera,
                f"Raw Distance: {normalized_distance:.2f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 255), 2
            )

            # Display smoothed distance
            cv2.putText(
                camera,
                f"Smoothed Distance: {smoothed_distance:.2f}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )

            # Display alpha
            cv2.putText(
                camera,
                f"Alpha: {alpha:.2f}",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2
            )

            # Display deadband
            cv2.putText(
                camera,
                f"Deadband: {deadband}",
                (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2
            )

        # Calculate actual video progress
        percentage = (
            frame_index / max(total_frames - 1, 1)
        ) * 100

        # ======================================
        # 8. DISPLAY SELECTED VIDEO FRAME
        # ======================================

        output = frames[frame_index].copy()

        cv2.putText(
            output, status,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 255), 2
        )

        cv2.putText(
            output,
            f"Frame: {frame_index}/{total_frames - 1}",
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 2
        )

        # Draw timeline background
        cv2.rectangle(
            output, (20, 330), (620, 345),
            (100, 100, 100), -1
        )

        bar_width = int(600 * percentage / 100)

        # Draw timeline progress
        if bar_width > 0:

            cv2.rectangle(
                output,
                (20, 330),
                (20 + bar_width, 345),
                (0, 255, 0), -1
            )

        # Display both windows
        cv2.imshow("Gesture Controller", camera)
        cv2.imshow("ChronoVision", output)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# ==========================================
# 9. CLEANUP
# ==========================================

finally:

    cap.release()
    detector.close()
    cv2.destroyAllWindows()

    print("ChronoVision closed successfully")
