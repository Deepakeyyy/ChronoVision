from pathlib import Path
ROOT = Path(__file__).resolve().parent
VIDEO_DIR = ROOT / "videos"
MODEL_PATH = ROOT / "hand_landmarker.task"
SCENES = [("Birds", "birds.mp4"), ("Sky", "sky.mp4"), ("Orange", "orange.mp4"), ("Flower", "flower.mp4")]
VIDEO_SIZE = (960, 540)
CACHE_LIMIT = 5 * 1024**3
ALPHA = 0.15
DEADBAND = 2
HOLD_DURATION = 0.5
MAX_SPEED = 3.0
NEUTRAL_ZONE = 0.05
TRANSITION_DURATION = 0.30
CAMERA_INDEX = 0
