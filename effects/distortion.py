import cv2
import numpy as np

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


