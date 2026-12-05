import math
import cv2
import mediapipe as mp
import time
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Configure the hand detection model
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

detector = vision.HandLandmarker.create_from_options(options)

# Define connections between hand landmarks
connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

cap = cv2.VideoCapture(0)

prev_time = time.perf_counter()
start_time = prev_time
last_timestamp = -1

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    height, width, channels = frame.shape

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    # Convert NumPy array to MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Generate increasing timestamps
    timestamp = int(
        (time.perf_counter() - start_time) * 1000
    )
    timestamp = max(timestamp, last_timestamp + 1)
    last_timestamp = timestamp

    # Detect hand landmarks
    result = detector.detect_for_video(
        mp_image, timestamp
    )

    for hand in result.hand_landmarks:

        points = []

        # Convert normalized coordinates to pixels
        for landmark in hand:

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            points.append((x, y))

        # Draw skeleton connections
        for a, b in connections:

            cv2.line(
                frame, points[a], points[b],
                (0, 255, 0), 2
            )

        # Draw landmarks and their IDs
        for i, (x, y) in enumerate(points):

            cv2.circle(
                frame, (x, y), 5,
                (0, 0, 255), -1
            )

            cv2.putText(
                frame, str(i), (x + 5, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (255, 255, 255), 1
            )
        
        # Extract fingertip coordinates
        x1, y1 = points[4]
        x2, y2 = points[8]

        # Calculate midpoint
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # Calculate Euclidean distance
        distance = math.hypot(x2 - x1, y2 - y1)

        # Highlight fingertips
        cv2.circle(frame, (x1, y1), 10, (255, 0, 255), -1)
        cv2.circle(frame, (x2, y2), 10, (255, 0, 255), -1)

        # Connect fingertips
        cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 255), 3)

        # Draw midpoint
        cv2.circle(frame, (cx, cy), 7, (0, 255, 0), -1)

        # Display distance
        cv2.putText(
            frame,
            f"Distance: {distance:.1f} px",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 255), 2
        )
        # Extract palm reference points
        wx, wy = points[0]
        mx, my = points[9]

        # Calculate palm length
        palm_length = math.hypot(mx - wx, my - wy)

        # Normalize fingertip distance
        normalized_distance = distance / max(palm_length, 1)

        # Draw palm reference line
        cv2.line(
            frame, (wx, wy), (mx, my),
            (0, 255, 0), 3
        )

        # Display normalized distance
        cv2.putText(
            frame,
            f"Normalized: {normalized_distance:.2f}",
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 255), 2
        )
        # Map normalized distance to percentage
        percentage = np.interp(
            normalized_distance,
            [0.1, 1.8],
            [0, 100]
        )

        # Calculate bar height
        bar_height = int(percentage * 2.5)

        # Draw empty progress bar
        cv2.rectangle(
            frame, (50, 200), (85, 450),
            (255, 255, 255), 2
        )

        # Fill progress bar
        cv2.rectangle(
            frame,
            (50, 450 - bar_height),
            (85, 450),
            (0, 255, 0), -1
        )

        # Display percentage
        cv2.putText(
            frame,
            f"{int(percentage)}%",
            (45, 190),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )

    # Calculate FPS
    current_time = time.perf_counter()

    fps = 1 / max(current_time - prev_time, 0.000001)

    prev_time = current_time

    cv2.putText(
        frame, f"FPS: {int(fps)}", (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1, (0, 255, 0), 2
    )

    cv2.putText(
        frame,
        f"Hands: {len(result.hand_landmarks)}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1, (0, 255, 0), 2
    )

    cv2.imshow("ChronoVision - Hand Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
detector.close()
cv2.destroyAllWindows()
