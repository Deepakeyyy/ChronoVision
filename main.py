import cv2
import mediapipe as mp
import numpy as np
import math
import time
from config import (SCENES, ALPHA, DEADBAND, HOLD_DURATION, MAX_SPEED, NEUTRAL_ZONE, TRANSITION_DURATION, CAMERA_INDEX)
from core.scene_manager import preload_scenes
from core.hand_tracker import create_detector
from core.gesture_recognition import calculate_angle, recognize_gesture
from core.time_controller import update_time
from effects.distortion import apply_time_effect
from interface.hud import draw_hud

def main():
    effects_enabled = True
    hud_enabled = True
    scene_index = 0
    scene_cache = preload_scenes()
    frames, video_fps = scene_cache[scene_index]
    transition_from = None
    transition_start = 0.0
    transition_duration = TRANSITION_DURATION
    last_visual = None
    total_frames = len(frames)
    scene_switch_latched = False
    scene_message = ""
    scene_message_until = 0.0

    # ==========================================
    # 2. CONFIGURE HAND DETECTION
    # ==========================================

    detector = create_detector()

    # ==========================================
    # 3. INITIALIZE VARIABLES
    # ==========================================

    cap = cv2.VideoCapture(CAMERA_INDEX)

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
    alpha = ALPHA
    deadband = DEADBAND

    smoothed_distance = None

    # Timestamp variables
    start_time = time.perf_counter()
    last_timestamp = -1

    # ==========================================
    # 4. REAL-TIME PROCESSING
    # ==========================================
    # Visual effects operate on copies, never on cached source frames.




    previous_time = time.perf_counter()
    time_locked = False
    previous_gesture = None
    gesture_start_time = None

    hold_duration = HOLD_DURATION
    control_mode = "POSITION"

    max_speed = MAX_SPEED
    playback_speed = 0.0

    neutral_zone = NEUTRAL_ZONE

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

            frame_index, frame_position, playback_speed, status = update_time(
                calibrated, time_locked, scene_changed, control_detected, smoothed_distance,
                control_mode, min_distance, max_distance, total_frames, frame_index,
                frame_position, deadband, max_speed, neutral_zone, video_fps, delta_time)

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


if __name__ == "__main__":
    main()
