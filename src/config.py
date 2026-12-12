from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw_landmarks"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# 15 nhãn ký hiệu VSL chính thức (nhãn code -> văn bản hiển thị & đọc gTTS)
LABEL_TO_VI = {
    "xin_chao": "Xin chào",
    "cam_on": "Cảm ơn",
    "xin_loi": "Xin lỗi",
    "tam_biet": "Tạm biệt",
    "giup_toi": "Giúp tôi",
    "dau": "Bị đau",
    "bac_si": "Bác sĩ",
    "benh_vien": "Bệnh viện",
    "an": "Ăn",
    "uong": "Uống",
    "nuoc": "Nước",
    "nha": "Nhà",
    "co": "Có",
    "khong": "Không",
    "khong_hieu": "Không hiểu",
}

ACTIONS = list(LABEL_TO_VI.keys())  # Danh sách 15 lớp cố định thứ tự 0..14
NUM_CLASSES = len(ACTIONS)

# Thông số chuỗi dữ liệu chuẩn hóa
NO_SEQUENCES = 60          # Số chuỗi gốc thu cho mỗi từ
SEQUENCE_LENGTH = 30       # 30 khung hình / chuỗi (~1 - 1.5 giây)
NUM_FEATURES = 126         # 2 bàn tay x 21 khớp x 3 tọa độ (x, y, z)
CONFIDENCE_THRESHOLD = 0.80