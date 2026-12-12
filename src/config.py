import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_BATCHES_DIR = BASE_DIR / "data" / "raw_batches"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
SAMPLE_VIDEOS_DIR = BASE_DIR / "data" / "sample_videos"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

HAND_LANDMARKER_PATH = MODELS_DIR / "hand_landmarker.task"
LABEL_MAP_PATH = MODELS_DIR / "label_map.json"

# Thông số chuỗi khớp 100% với dữ liệu trích xuất từ Kaggle
NUM_CLASSES = 100
SEQUENCE_LENGTH = 20       # 20 khung hình / chuỗi
NUM_FEATURES = 126         # 2 bàn tay x 21 khớp x 3 tọa độ (x, y, z)
CONFIDENCE_THRESHOLD = 0.70


def load_label_map() -> dict:
    if not LABEL_MAP_PATH.exists():
        return {}
    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        return json.load(f)