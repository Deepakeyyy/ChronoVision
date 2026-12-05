import cv2
import numpy as np
import math
from config import VIDEO_DIR, SCENES, VIDEO_SIZE, CACHE_LIMIT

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
                raise RuntimeError("Scene cache exceeds configured budget; shorten videos or reduce VIDEO_SIZE in config.py.")
            loaded.append(resized)
    finally:
        video.release()
    if not loaded:
        raise RuntimeError(f"Could not load scene: {path}")
    print(f"Scene: {name} | {len(loaded)} frames | {fps:.2f} FPS")
    return loaded, fps


def preload_scenes():
    cache = []
    used = 0
    for index in range(len(SCENES)):
        frames, fps = load_scene(index, CACHE_LIMIT - used)
        used += sum(frame.nbytes for frame in frames)
        cache.append((frames, fps))
    print(f"Scene cache: {used / 1024**3:.2f} GiB")
    return cache
