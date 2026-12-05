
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
video_fps = video.get(cv2.CAP_PROP_FPS)

if not math.isfinite(video_fps) or video_fps <= 0:
    video_fps = 30.0

print("Original Video FPS:", video_fps)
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

# Calibration variables
min_distance = None
max_distance = None

calibrated = False
current_distance = None

calibration_message = "Pinch fingers and press M"

# Smoothing and deadband
alpha = 0.15
deadband = 2

smoothed_distance = None

# Timestamp variables
start_time = time.perf_counter()
last_timestamp = -1

# ==========================================
# 4. REAL-TIME PROCESSING
# ==========================================
def calculate_angle(a, b, c):

    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    ba = a - b
    bc = c - b

    dot_product = np.dot(ba, bc)

    magnitude = (
        np.linalg.norm(ba)
        * np.linalg.norm(bc)
    )

    if magnitude == 0:
        return 0.0

    cosine = dot_product / magnitude

    cosine = np.clip(cosine, -1.0, 1.0)

    angle = np.degrees(np.arccos(cosine))

    return angle
def recognize_gesture(fingers):

    if fingers == [0, 0, 0, 0]:
        return "FIST"

    elif fingers == [1, 1, 1, 1]:
        return "OPEN PALM"

    elif fingers == [1, 1, 0, 0]:
        return "PEACE"

    elif fingers == [1, 0, 0, 0]:
        return "POINTING"

    elif fingers == [1, 0, 0, 1]:
        return "ROCK"

    elif fingers == [1, 1, 1, 0]:
        return "THREE FINGERS"

    elif fingers == [0, 0, 0, 1]:
        return "PINKY"

    else:
        return "UNKNOWN"
previous_time = time.perf_counter()
time_locked = False
previous_gesture = None
gesture_start_time = None

hold_duration = 0.5
waiting_for_release = False
control_mode = "POSITION"

max_speed = 3.0
playback_speed = 0.0

neutral_zone = 0.05

frame_position = float(frame_index)

previous_update_time = time.perf_counter()
mode_switch_latched = False
try:

    while True:

        ret, camera = cap.read()
        current_update_time = time.perf_counter()

        delta_time = (
            current_update_time - previous_update_time
        )

        previous_update_time = current_update_time

        delta_time = min(delta_time, 0.1)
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

        status = "PAUSED" if calibrated else "CALIBRATING"

        # Reset current measurement every frame
        current_distance = None

        # Reset smoothing if hand disappears
        if not result.hand_landmarks or not result.hand_world_landmarks:
            if time_locked:
                status = "TIME LOCKED"
            smoothed_distance = None
            previous_gesture = None
            gesture_start_time = None
            playback_speed = 0.0
            mode_switch_latched = False

        # ======================================
        # 5. EXTRACT HAND LANDMARKS
        # ======================================

        for hand, world_hand in zip(
            result.hand_landmarks,
            result.hand_world_landmarks
        ):

            points = []

            for landmark in hand:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                points.append((x, y))
            
            world_points = []

            for landmark in world_hand:

                world_points.append((
                    landmark.x,
                    landmark.y,
                    landmark.z
                ))
            index_angle = calculate_angle(
                world_points[5],
                world_points[6],
                world_points[7]
            )

            middle_angle = calculate_angle(
                world_points[9],
                world_points[10],
                world_points[11]
            )

            ring_angle = calculate_angle(
                world_points[13],
                world_points[14],
                world_points[15]
            )

            little_angle = calculate_angle(
                world_points[17],
                world_points[18],
                world_points[19]
            )
            fingers = []

            angles = [index_angle, middle_angle, ring_angle, little_angle]
            for angle in angles:

                if angle >= 145:
                    fingers.append(1)

                else:
                    fingers.append(0)
            names = ["Index", "Middle", "Ring", "Little"]
            gesture = recognize_gesture(fingers)
            now = time.perf_counter()

            if gesture != previous_gesture:

                previous_gesture = gesture
                gesture_start_time = now

            gesture_duration = now - gesture_start_time
            # Time locking and unlocking
            if calibrated:

                if gesture == "FIST":

                    if gesture_duration >= hold_duration:
                        time_locked = True

                elif gesture == "OPEN PALM":

                    if time_locked and gesture_duration >= hold_duration:
                        time_locked = False
                        waiting_for_release = True

                elif gesture not in ("UNKNOWN", "PEACE"):

                    waiting_for_release = False
            # Hold PEACE to switch modes once per gesture.
            if gesture == "PEACE":
                if (calibrated and not time_locked
                        and not waiting_for_release
                        and gesture_duration >= hold_duration
                        and not mode_switch_latched):
                    control_mode = (
                        "VELOCITY" if control_mode == "POSITION"
                        else "POSITION"
                    )
                    frame_position = float(frame_index)
                    playback_speed = 0.0
                    mode_switch_latched = True
                    print("Control Mode:", control_mode)
            elif gesture != "UNKNOWN":
                mode_switch_latched = False

            cv2.putText(
                camera,
                f"Hold: {gesture_duration:.2f}s",
                (20, 420),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )
            #print(
            #    [round(a, 1) for a in angles],
            #    fingers,
            #    gesture
            #)
            cv2.putText(
                camera,
                f"Gesture: {gesture}",
                (20, 390),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )
            for i in range(4):

                cv2.putText(
                    camera,
                    f"{names[i]}: {angles[i]:.1f}",
                    (20, 240 + i * 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )
            # Fingertip coordinates
            x1, y1 = points[4]
            x2, y2 = points[8]

            # Palm reference coordinates
            wx, wy = points[0]
            mx, my = points[9]

            # Fingertip distance
            distance = math.hypot(
                x2 - x1, y2 - y1
            )

            # Palm length
            palm_length = math.hypot(
                mx - wx, my - wy
            )

            # Normalize distance
            normalized_distance = (
                distance / max(palm_length, 1)
            )

            # Store current measurement
            current_distance = normalized_distance

            # ==================================
            # 6. EXPONENTIAL SMOOTHING
            # ==================================

            if smoothed_distance is None:

                smoothed_distance = normalized_distance

            else:

                smoothed_distance = (
                    alpha * normalized_distance
                    + (1 - alpha) * smoothed_distance
                )

            # ==================================
            # 7. CONTROL VIDEO TIME
            # ==================================

            playback_speed = 0.0

            if not calibrated:
                status = "CALIBRATING"
            elif time_locked:
                status = "TIME LOCKED"
            elif waiting_for_release:
                status = "WAITING FOR RELEASE"
            elif gesture == "FIST":
                status = "CONFIRMING LOCK"
            elif gesture == "PEACE":
                status = "MODE SWITCH"
            elif gesture == "UNKNOWN":
                status = "GESTURE UNCERTAIN"
            elif control_mode == "POSITION":
                target_frame = int(np.interp(
                    smoothed_distance,
                    [min_distance, max_distance],
                    [0, total_frames - 1]
                ))
                difference = abs(target_frame - frame_index)
                if difference > deadband or (
                    target_frame in (0, total_frames - 1)
                    and difference > 0
                ):
                    status = "FORWARD" if target_frame > frame_index else "REVERSE"
                    frame_index = target_frame
                else:
                    status = "FROZEN"
                frame_position = float(frame_index)

            elif control_mode == "VELOCITY":
                ratio = np.interp(
                    smoothed_distance,
                    [min_distance, max_distance],
                    [0.0, 1.0]
                )
                playback_speed = float(np.interp(
                    ratio, [0.0, 0.5, 1.0],
                    [-max_speed, 0.0, max_speed]
                ))
                if abs(ratio - 0.5) <= neutral_zone:
                    playback_speed = 0.0

                frame_position += playback_speed * video_fps * delta_time
                frame_position = float(np.clip(
                    frame_position, 0, total_frames - 1
                ))
                frame_index = int(frame_position)
                if playback_speed > 0:
                    status = "FORWARD"
                elif playback_speed < 0:
                    status = "REVERSE"
                else:
                    status = "FROZEN"

                if ((frame_position == 0 and playback_speed < 0)
                    or (frame_position == total_frames - 1 and playback_speed > 0)):
                    playback_speed = 0.0
                    status = "VIDEO LIMIT"

            # ==================================
            # 8. VISUALIZE GESTURE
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
                0.7, (0, 255, 255), 2
            )

            # Display smoothed distance
            cv2.putText(
                camera,
                f"Smoothed Distance: {smoothed_distance:.2f}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

        # ======================================
        # 9. DISPLAY CALIBRATION INFORMATION
        # ======================================

        min_text = (
            f"{min_distance:.2f}"
            if min_distance is not None
            else "Not set"
        )

        max_text = (
            f"{max_distance:.2f}"
            if max_distance is not None
            else "Not set"
        )

        cv2.putText(
            camera,
            f"Minimum: {min_text}",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (255, 255, 255), 2
        )

        cv2.putText(
            camera,
            f"Maximum: {max_text}",
            (20, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (255, 255, 255), 2
        )

        cv2.putText(
            camera,
            f"Alpha: {alpha} | Deadband: {deadband}",
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (255, 255, 255), 2
        )

        calibration_color = (
            (0, 255, 0)
            if calibrated
            else (0, 255, 255)
        )

        cv2.putText(
            camera,
            calibration_message,
            (20, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, calibration_color, 2
        )

        cv2.putText(
            camera,
            "M: Min | N: Max | R: Reset | Q: Quit",
            (20, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (255, 255, 255), 2
        )

        # Calculate actual video progress
        percentage = (
            frame_index / max(total_frames - 1, 1)
        ) * 100

        # ======================================
        # 10. DISPLAY SELECTED VIDEO FRAME
        # ======================================

        output = frames[frame_index].copy()
        cv2.putText(
            output, f"Mode: {control_mode}", (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2
        )
        if control_mode == "VELOCITY":
            cv2.putText(
                output, f"Speed: {playback_speed:+.2f}x", (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
            )
        lock_text = (
            "LOCKED" if time_locked else "UNLOCKED"
        )

        lock_color = (
            (0, 0, 255) if time_locked
            else (0, 255, 0)
        )

        cv2.putText(
            output,
            lock_text,
            (450, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            lock_color,
            2
        )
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

        cv2.putText(
            output,
            f"Progress: {percentage:.1f}%",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 2
        )

        # Timeline background
        cv2.rectangle(
            output,
            (20, 330), (620, 345),
            (100, 100, 100), -1
        )

        bar_width = int(600 * percentage / 100)

        # Timeline progress
        if bar_width > 0:

            cv2.rectangle(
                output,
                (20, 330),
                (20 + bar_width, 345),
                (0, 255, 0), -1
            )
        current_time = time.perf_counter()

        fps = 1 / max(current_time - previous_time, 1e-6)

        previous_time = current_time

        cv2.putText(
            camera,
            f"FPS: {fps:.1f}",
            (width - 150, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        # Display both windows
        cv2.imshow("Gesture Controller", camera)
        cv2.imshow("ChronoVision", output)

        # ======================================
        # 11. KEYBOARD CALIBRATION
        # ======================================

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        # Capture minimum distance
        elif key == ord('m'):

            if current_distance is not None:

                min_distance = current_distance
                max_distance = None
                calibrated = False

                calibration_message = (
                    "Spread fingers and press N"
                )

                print(
                    f"Minimum distance: {min_distance:.3f}"
                )

            else:
                calibration_message = "No hand detected"

        # Capture maximum distance
        elif key == ord('n'):

            if current_distance is None:

                calibration_message = "No hand detected"

            elif min_distance is None:

                calibration_message = "Set minimum using M first"

            else:

                max_distance = current_distance
                calibrated = False

                print(
                    f"Maximum distance: {max_distance:.3f}"
                )

        # Reset calibration
        elif key == ord('r'):

            min_distance = None
            max_distance = None

            calibrated = False
            current_distance = None
            smoothed_distance = None

            frame_index = 0
            percentage = 0
            control_mode = "POSITION"
            playback_speed = 0.0
            frame_position = 0.0
            mode_switch_latched = False
            time_locked = False
            waiting_for_release = False
            previous_gesture = None
            gesture_start_time = None
            calibration_message = (
                "Pinch fingers and press M"
            )

            print("Calibration reset")

        # ======================================
        # 12. VALIDATE CALIBRATION
        # ======================================

        if (
            key in (ord('m'), ord('n'))
            and current_distance is not None
            and min_distance is not None
            and max_distance is not None
        ):

            if max_distance - min_distance >= 0.1:

                calibrated = True
                previous_gesture = None
                gesture_start_time = None
                mode_switch_latched = False
                smoothed_distance = current_distance

                calibration_message = (
                    "Calibration successful!"
                )

                print("Calibration successful!")

                print(
                    f"Range: {min_distance:.3f} "
                    f"to {max_distance:.3f}"
                )

            else:

                calibrated = False

                calibration_message = (
                    "Invalid range. Recalibrate using R"
                )

                print("Invalid calibration range")

# ==========================================
# 13. CLEANUP
# ==========================================

finally:

    cap.release()
    detector.close()
    cv2.destroyAllWindows()

    print("ChronoVision closed successfully")
