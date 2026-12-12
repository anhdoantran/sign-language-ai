import cv2
import numpy as np
import mediapipe as mp
from src import config

try:
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision as mp_vision
except ImportError:
    BaseOptions = mp.tasks.BaseOptions
    mp_vision = mp.tasks.vision


def create_hand_landmarker(running_mode: str = "VIDEO"):
    if not config.HAND_LANDMARKER_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file model MediaPipe tại: {config.HAND_LANDMARKER_PATH}"
        )

    mode = (
        mp_vision.RunningMode.VIDEO
        if running_mode.upper() == "VIDEO"
        else mp_vision.RunningMode.IMAGE
    )
    # Đọc trực tiếp byte buffer để tránh lỗi đường dẫn Windows trong C++ của MediaPipe
    model_bytes = config.HAND_LANDMARKER_PATH.read_bytes()
    options = mp_vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=model_bytes),
        running_mode=mode,
        num_hands=2,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


def extract_126_from_result(res_hand) -> np.ndarray:
    """Trả về vector 126 chiều: [Tay trái (63), Tay phải (63)] khớp 100% với Kaggle."""
    lh = np.zeros(63, dtype=np.float32)
    rh = np.zeros(63, dtype=np.float32)
    if res_hand and res_hand.hand_landmarks:
        for hand_lms, handed in zip(res_hand.hand_landmarks, res_hand.handedness):
            vec = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_lms], dtype=np.float32
            ).flatten()
            if handed[0].category_name == "Left":
                lh = vec
            else:
                rh = vec
    return np.concatenate([lh, rh])