
import cv2
import mediapipe as mp
import numpy as np
import math
import time
from pathlib import Path

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==========================================
# 1. LOAD AND CACHE VIDEO FRAMES
# ==========================================

VIDEO_DIR = Path(__file__).resolve().parent / "videos"
SCENES = [("Birds", "birds.mp4"), ("Sky", "sky.mp4"),
          ("Orange", "orange.mp4"), ("Flower", "flower.mp4")]


# Match the HUD resolution to avoid downscale-then-upscale loss.
VIDEO_SIZE = (960, 540)
effects_enabled = True
hud_enabled = True


def fit_frame(frame, size):
    w, h = size
    ih, iw = frame.shape[:2]
    scale = min(w / iw, h / ih)
    nw, nh = max(1, round(iw * scale)), max(1, round(ih * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    x, y = (w - nw) // 2, (h - nh) // 2
    canvas[y:y+nh, x:x+nw] = resized
    return canvas


def load_scene(index, byte_budget):
    name, filename = SCENES[index]
    path = VIDEO_DIR / filename
    video = cv2.VideoCapture(str(path))
    loaded = []
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            resized = fit_frame(frame, VIDEO_SIZE)
            if (len(loaded) + 1) * resized.nbytes > byte_budget:
                raise RuntimeError("Scene cache exceeds 3 GiB; shorten videos or set VIDEO_SIZE to (640, 360).")
            loaded.append(resized)
    finally:
        video.release()
    if not loaded:
        raise RuntimeError(f"Could not load scene: {path}")
    print(f"Scene: {name} | {len(loaded)} frames | {fps:.2f} FPS")
    return loaded, fps


scene_index = 0
# Preload once, before opening the webcam. Limit decoded cache to 3 GiB.
CACHE_LIMIT = 5 * 1024**3
scene_cache = []
cache_bytes = 0
for index in range(len(SCENES)):
    cached_frames, cached_fps = load_scene(index, CACHE_LIMIT - cache_bytes)
    cache_bytes += sum(frame.nbytes for frame in cached_frames)
    scene_cache.append((cached_frames, cached_fps))
print(f"Scene cache: {cache_bytes / 1024**3:.2f} GiB")
frames, video_fps = scene_cache[scene_index]
transition_from = None
transition_start = 0.0
transition_duration = 0.30
last_visual = None
total_frames = len(frames)
scene_switch_latched = False
scene_message = ""
scene_message_until = 0.0

# ==========================================
# 2. CONFIGURE HAND DETECTION
# ==========================================

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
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

calibration_message = "Right hand: pinch and press M"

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
# Visual effects operate on copies, never on cached source frames.
def apply_time_effect(frame, frames, index, status, locked, speed):
    if locked:
        tint = np.full_like(frame, (220, 125, 45))  # OpenCV BGR
        return cv2.addWeighted(frame, 0.72, tint, 0.28, 0), "TIME FREEZE"
    if abs(speed) >= 1.5 and status in ("FORWARD", "REVERSE"):
        size = 9 if abs(speed) < 2.5 else 15
        kernel = np.zeros((size, size), dtype=np.float32)
        kernel[size // 2, :] = 1.0 / size
        blurred = cv2.filter2D(frame, -1, kernel)
        return cv2.addWeighted(frame, 0.4, blurred, 0.6, 0), "ACCELERATION"
    if status == "REVERSE":
        b, g, r = cv2.split(frame)
        h, w = frame.shape[:2]
        b = cv2.warpAffine(b, np.float32([[1, 0, -5], [0, 1, 0]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
        r = cv2.warpAffine(r, np.float32([[1, 0, 5], [0, 1, 0]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
        return cv2.merge((b, g, r)), "TIME GLITCH"
    if status == "FORWARD":
        echo = cv2.addWeighted(frame, 0.8, frames[max(0, index - 3)], 0.2, 0)
        echo = cv2.addWeighted(echo, 0.9, frames[max(0, index - 6)], 0.1, 0)
        return echo, "TEMPORAL ECHO"
    return frame, "ORIGINAL"


def draw_hud(frame, scene_index, scenes, mode, status, locked, speed,
             progress, effect, frame_index, total_frames, fps, calibrated,
             command_detected, control_detected, message=''):
    # OpenCV uses BGR. Draw on a separate display canvas.
    canvas = frame.copy() if frame.shape[:2] == (540, 960) else cv2.resize(frame, (960, 540), interpolation=cv2.INTER_CUBIC)
    cyan = (235, 220, 70)
    white = (235, 245, 250)
    muted = (160, 175, 185)
    accent = (80, 90, 255) if locked else cyan
    overlay = canvas.copy()
    for a, b in [((0, 0), (959, 79)), ((0, 438), (959, 539)),
                 ((16, 96), (245, 180)), ((716, 96), (944, 180))]:
        cv2.rectangle(overlay, a, b, (12, 20, 28), -1)
    canvas = cv2.addWeighted(overlay, .78, canvas, .22, 0)
    def text(value, x, y, scale=.48, color=white, thickness=1):
        cv2.putText(canvas, str(value), (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thickness, cv2.LINE_AA)
    text('CHRONOVISION', 24, 34, .85, cyan, 2)
    text('TEMPORAL CONTROL SYSTEM  /  019', 25, 59, .43, muted)
    text('TRACKING FPS  %04.1f' % fps, 720, 30, .48, white)
    text('TIME LOCKED' if locked else 'TIME UNLOCKED', 720, 57, .55, accent, 2)
    cv2.line(canvas, (24, 78), (936, 78), cyan, 1, cv2.LINE_AA)
    text('ACTIVE SCENE  %02d/%02d' % (scene_index+1, len(scenes)), 28, 117, .43, muted)
    text(scenes[scene_index][0].upper(), 28, 145, .76, white, 2)
    text('FX / ' + effect, 28, 169, .43, cyan)
    text('TEMPORAL STATE', 728, 117, .43, muted)
    text(status, 728, 144, .49, accent, 1)
    text(mode + ('  %+.2fx' % speed if mode == 'VELOCITY' else ''), 728, 169, .48, white)
    for x, y, dx, dy in [(18, 196, 1, 1), (942, 196, -1, 1), (18, 420, 1, -1), (942, 420, -1, -1)]:
        cv2.line(canvas, (x,y), (x+dx*22,y), cyan, 2, cv2.LINE_AA)
        cv2.line(canvas, (x,y), (x,y+dy*22), cyan, 2, cv2.LINE_AA)
    if message:
        text(message, 28, 210, .52, cyan)
    text('LEFT / COMMAND: ' + ('ONLINE' if command_detected else 'OFFLINE'), 24, 459, .43, cyan if command_detected else muted)
    text('RIGHT / TIME: ' + ('ONLINE' if control_detected else 'OFFLINE'), 370, 459, .43, cyan if control_detected else muted)
    text('CALIBRATED' if calibrated else 'CALIBRATION REQUIRED', 728, 459, .43, white)
    p = float(np.clip(progress, 0, 100))
    x0, x1, y = 24, 936, 485
    pos = int(x0+(x1-x0)*p/100)
    cv2.line(canvas, (x0,y), (x1,y), (75,85,95), 5, cv2.LINE_AA)
    cv2.line(canvas, (x0,y), (pos,y), accent, 5, cv2.LINE_AA)
    for i in range(21):
        x = int(x0+(x1-x0)*i/20)
        cv2.line(canvas, (x,y+8), (x,y+ (17 if i%5==0 else 12)), muted, 1)
    cv2.circle(canvas, (pos,y), 6, white, -1, cv2.LINE_AA)
    text('FRAME %d / %d' % (frame_index, total_frames-1), 24, 525, .48, muted)
    text('%05.1f%%' % p, 850, 525, .65, accent, 2)
    return canvas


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
control_mode = "POSITION"

max_speed = 3.0
playback_speed = 0.0

neutral_zone = 0.05

frame_position = float(frame_index)

previous_update_time = time.perf_counter()
mode_switch_latched = False
command_hand = "Left"
control_hand = "Right"

command_detected = False
control_detected = False

command_gesture = None
control_distance = None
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
        command_detected = False
        control_detected = False

        command_gesture = None
        control_distance = None
        # ======================================
        # 5. EXTRACT HAND LANDMARKS
        # ======================================

        for hand, world_hand, handedness in zip(
            result.hand_landmarks,
            result.hand_world_landmarks,
            result.handedness
        ):

            hand_label = handedness[0].category_name

            hand_label = (
                "Left" if hand_label == "Right" else "Right"
            )

            points = []

            for landmark in hand:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                points.append((x, y))

            if hand_label == command_hand:

                role = "COMMAND"
                role_color = (0, 255, 255)

            else:

                role = "TIME CONTROL"
                role_color = (255, 255, 0)

            cv2.putText(
                camera,
                role,
                (points[0][0], points[0][1] + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                role_color,
                2
            )
            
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
            gesture = recognize_gesture(fingers)
            if hand_label == command_hand:

                command_detected = True
                command_gesture = gesture

            elif hand_label == control_hand:

                control_detected = True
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
            if hand_label == control_hand:

                control_distance = normalized_distance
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

        # Independent command engine: left hand only
        gesture_duration = 0.0
        scene_changed = False
        if command_detected:
            now = time.perf_counter()
            if command_gesture != previous_gesture or gesture_start_time is None:
                previous_gesture = command_gesture
                gesture_start_time = now
            gesture_duration = now - gesture_start_time
            if calibrated and gesture_duration >= hold_duration:
                if command_gesture == "FIST":
                    time_locked = True
                elif command_gesture == "OPEN PALM":
                    time_locked = False
                elif command_gesture == "PEACE" and not time_locked and not mode_switch_latched:
                    control_mode = "VELOCITY" if control_mode == "POSITION" else "POSITION"
                    frame_position = float(frame_index)
                    mode_switch_latched = True
                    print("Mode:", control_mode)
                elif (command_gesture in ("POINTING", "ROCK")
                      and not time_locked and not scene_switch_latched):
                    scene_switch_latched = True
                    step = 1 if command_gesture == "POINTING" else -1
                    next_index = (scene_index + step) % len(SCENES)
                    # Preserve normalized timeline position and the last visible image.
                    progress = frame_position / max(total_frames - 1, 1)
                    transition_from = (last_visual.copy() if last_visual is not None
                                       else frames[frame_index].copy())
                    frames, video_fps = scene_cache[next_index]
                    scene_index = next_index
                    total_frames = len(frames)
                    frame_position = float(np.clip(progress, 0, 1)) * (total_frames - 1)
                    frame_index = int(frame_position)
                    transition_start = time.perf_counter()
                    scene_changed = True
                    scene_message = "Scene changed"
                    scene_message_until = time.perf_counter() + 2.0
            if command_gesture not in ("POINTING", "ROCK", "UNKNOWN"):
                scene_switch_latched = False
            if command_gesture not in ("PEACE", "UNKNOWN"):
                mode_switch_latched = False
        else:
            previous_gesture = None
            gesture_start_time = None
            mode_switch_latched = False
            scene_switch_latched = False

        # Independent smoothing: right hand only
        current_distance = control_distance
        if control_detected and control_distance is not None:
            if smoothed_distance is None:
                smoothed_distance = control_distance
            else:
                smoothed_distance = alpha * control_distance + (1 - alpha) * smoothed_distance
        else:
            smoothed_distance = None

        # Independent temporal engine: once per webcam frame
        playback_speed = 0.0

        if not calibrated:

            status = "CALIBRATING"

        elif time_locked:

            status = "TIME LOCKED"

        elif scene_changed:

            status = "SCENE CHANGED"

        elif not control_detected or smoothed_distance is None:

            status = "NO CONTROL HAND"

        elif control_mode == "POSITION":

            target_frame = int(np.interp(
                smoothed_distance,
                [min_distance, max_distance],
                [0, total_frames - 1]
            ))

            difference = abs(
                target_frame - frame_index
            )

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

            frame_position = float(frame_index)

        elif control_mode == "VELOCITY":

            # Normalize distance between 0 and 1
            ratio = np.interp(
                smoothed_distance,
                [min_distance, max_distance],
                [0.0, 1.0]
            )

            # Convert distance to signed speed
            playback_speed = np.interp(
                ratio,
                [0.0, 0.5, 1.0],
                [-max_speed, 0.0, max_speed]
            )

            # Neutral zone
            if abs(ratio - 0.5) <= neutral_zone:

                playback_speed = 0.0

            # Update fractional frame position
            frame_position += (
                playback_speed
                * video_fps
                * delta_time
            )

            # Prevent crossing video boundaries
            frame_position = float(np.clip(
                frame_position,
                0,
                total_frames - 1
            ))

            frame_index = int(frame_position)

            if playback_speed > 0:

                status = "FORWARD"

            elif playback_speed < 0:

                status = "REVERSE"

            else:

                status = "FROZEN"

            if (
                frame_position == 0
                and playback_speed < 0
            ) or (
                frame_position == total_frames - 1
                and playback_speed > 0
            ):

                playback_speed = 0.0
                status = "VIDEO LIMIT"

        # Independent hand information
        cv2.putText(camera, f"Command: {command_gesture or 'NONE'}", (20, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(camera, f"Hold: {gesture_duration:.2f}s", (20, 275),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if control_detected and smoothed_distance is not None:
            cv2.putText(camera, f"Raw: {control_distance:.2f}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(camera, f"Smoothed: {smoothed_distance:.2f}", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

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
            "M/N: Calibrate | E: FX | H: HUD | R: Reset | Q: Quit",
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

        if effects_enabled:
            output, effect_name = apply_time_effect(
                frames[frame_index].copy(), frames, frame_index,
                status, time_locked, playback_speed
            )
        else:
            output, effect_name = frames[frame_index].copy(), "OFF"
        # Time-based crossfade; no sleep or blocking loop.
        if transition_from is not None:
            blend = min(1.0, (time.perf_counter() - transition_start) / transition_duration)
            output = cv2.addWeighted(transition_from, 1.0 - blend, output, blend, 0)
            if blend >= 1.0:
                transition_from = None
        last_visual = output.copy()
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
        if hud_enabled:
            output = draw_hud(output, scene_index, SCENES, control_mode, status,
                          time_locked, playback_speed, percentage, effect_name,
                          frame_index, total_frames, fps, calibrated,
                          command_detected, control_detected,
                          scene_message if time.perf_counter() < scene_message_until else '')
        # Display both windows
        cv2.imshow("Gesture Controller", camera)
        cv2.imshow("ChronoVision", output)

        # ======================================
        # 11. KEYBOARD CALIBRATION
        # ======================================

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord("e"):
            effects_enabled = not effects_enabled
        elif key == ord("h"):
            hud_enabled = not hud_enabled

        # Capture minimum distance
        elif key == ord('m'):

            if current_distance is not None:

                min_distance = current_distance
                max_distance = None
                calibrated = False

                calibration_message = (
                    "Right hand: spread and press N"
                )

                print(
                    f"Minimum distance: {min_distance:.3f}"
                )

            else:
                calibration_message = "No right hand detected"

        # Capture maximum distance
        elif key == ord('n'):

            if current_distance is None:

                calibration_message = "No right hand detected"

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
            command_detected = False
            control_detected = False

            command_gesture = None
            control_distance = None
            smoothed_distance = None
            control_mode = "POSITION"
            playback_speed = 0.0
            frame_position = 0.0
            mode_switch_latched = False
            scene_switch_latched = False
            scene_message_until = 0.0
            transition_from = None
            last_visual = None
            frame_index = 0
            percentage = 0
            time_locked = False
            previous_gesture = None
            gesture_start_time = None
            calibration_message = (
                "Right hand: pinch and press M"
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
