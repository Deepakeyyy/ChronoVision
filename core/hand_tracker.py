from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from config import MODEL_PATH

def create_detector():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Missing hand model: {MODEL_PATH}")
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5)
    return vision.HandLandmarker.create_from_options(options)
