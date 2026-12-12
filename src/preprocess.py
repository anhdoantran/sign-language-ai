import json
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from src import config


def augment_sequence(seq: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """Tạo 2 biến thể vật lý hợp lệ từ 1 chuỗi gốc (20, 126)."""
    T, D = seq.shape
    augmented = []

    # 1. Nhiễu Gaussian nhẹ + dịch chuyển không gian nhỏ (mô phỏng lệch góc ngồi)
    s1 = seq.copy().reshape(T, 42, 3)
    active = (s1 != 0.0).any(axis=-1, keepdims=True)
    shift_xy = rng.uniform(-0.04, 0.04, size=(1, 1, 2)).astype(np.float32)
    noise = rng.normal(0.0, 0.008, size=s1.shape).astype(np.float32)
    s1[:, :, :2] += shift_xy
    s1 += noise
    s1 = np.where(active, s1, 0.0).reshape(T, D).astype(np.float32)
    augmented.append(s1)

    # 2. Biến thiên tốc độ cử chỉ (0.85x - 1.15x)
    speed = rng.uniform(0.85, 1.15)
    orig_idx = np.linspace(0, T - 1, T)
    warped_idx = np.clip(np.linspace(0, (T - 1) * speed, T), 0, T - 1)
    s2 = np.empty_like(seq)
    for d in range(D):
        s2[:, d] = np.interp(warped_idx, orig_idx, seq[:, d])
    augmented.append(s2.astype(np.float32))

    return augmented


def run_preprocessing():
    config.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.SAMPLE_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    npz_files = sorted(config.DATA_BATCHES_DIR.rglob("dataset_*.npz"))
    if not npz_files:
        raise FileNotFoundError(
            f"Không tìm thấy file dataset_*.npz trong {config.DATA_BATCHES_DIR}. "
            "Kiểm tra lại xem bạn đã copy 2 thư mục giải nén vào data\\raw_batches chưa."
        )

    X_tr_all, y_tr_all = [], []
    X_te_all, y_te_all = [], []

    for npz_path in npz_files:
        print(f"Đang nạp: {npz_path.name}")
        data = np.load(npz_path)
        X_tr_all.append(data["X_train"])
        y_tr_all.append(data["y_train"])
        X_te_all.append(data["X_test"])
        y_te_all.append(data["y_test"])

    # Gộp tất cả file label_map_*.json
    merged_labels = {}
    for jf in sorted(config.DATA_BATCHES_DIR.rglob("label_map_*.json")):
        with open(jf, "r", encoding="utf-8") as f:
            merged_labels.update(json.load(f))

    # Copy hand_landmarker.task vào models/
    task_files = list(config.DATA_BATCHES_DIR.rglob("hand_landmarker.task"))
    if task_files and not config.HAND_LANDMARKER_PATH.exists():
        shutil.copy2(task_files[0], config.HAND_LANDMARKER_PATH)

    # Gom 100 video mẫu vào data/sample_videos/
    for vf in config.DATA_BATCHES_DIR.rglob("*.mp4"):
        shutil.copy2(vf, config.SAMPLE_VIDEOS_DIR / vf.name)

    X_train_full = np.concatenate(X_tr_all, axis=0).astype(np.float32)
    y_train_full = np.concatenate(y_tr_all, axis=0).astype(np.int64)
    X_test = np.concatenate(X_te_all, axis=0).astype(np.float32)
    y_test = np.concatenate(y_te_all, axis=0).astype(np.int64)

    # Sắp xếp label_map theo thứ tự ID 0..99
    sorted_labels = {
        str(k): merged_labels[str(k)]
        for k in sorted(int(x) for x in merged_labels.keys())
    }
    with open(config.LABEL_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(sorted_labels, f, ensure_ascii=False, indent=2)

    # Chia 15% Validation từ Train gốc (phân tầng theo từng lớp), giữ nguyên Test độc lập
    X_train_orig, X_val, y_train_orig, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.15, stratify=y_train_full, random_state=42
    )

    # Tăng cường dữ liệu CHỈ trên tập Train (gốc + 2 biến thể = gấp 3 lần)
    rng = np.random.default_rng(seed=42)
    X_train_list = list(X_train_orig)
    y_train_list = list(y_train_orig)

    for seq, lbl in zip(X_train_orig, y_train_orig):
        for aug_seq in augment_sequence(seq, rng):
            X_train_list.append(aug_seq)
            y_train_list.append(lbl)

    X_train = np.array(X_train_list, dtype=np.float32)
    y_train = np.array(y_train_list, dtype=np.int64)

    perm = rng.permutation(len(X_train))
    X_train, y_train = X_train[perm], y_train[perm]

    # Lưu dữ liệu đã xử lý
    np.save(config.DATA_PROCESSED_DIR / "X_train.npy", X_train)
    np.save(config.DATA_PROCESSED_DIR / "y_train.npy", y_train)
    np.save(config.DATA_PROCESSED_DIR / "X_val.npy", X_val)
    np.save(config.DATA_PROCESSED_DIR / "y_val.npy", y_val)
    np.save(config.DATA_PROCESSED_DIR / "X_test.npy", X_test)
    np.save(config.DATA_PROCESSED_DIR / "y_test.npy", y_test)

    # Xuất bảng thống kê 100 lớp & biểu đồ phân bố cho báo cáo
    rows = []
    for k_str, info in sorted_labels.items():
        k = int(k_str)
        rows.append(
            {
                "ID": k,
                "Gloss": info["gloss"],
                "Train_Orig": int((y_train_orig == k).sum()),
                "Train_Aug": int((y_train == k).sum()),
                "Val": int((y_val == k).sum()),
                "Test": int((y_test == k).sum()),
            }
        )
    df_sum = pd.DataFrame(rows)
    df_sum.to_csv(
        config.RESULTS_DIR / "g2_dataset_summary_100.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plt.figure(figsize=(14, 5))
    plt.bar(df_sum["ID"], df_sum["Train_Aug"], label="Train (Sau Augmentation)", color="#1B365D")
    plt.bar(df_sum["ID"], df_sum["Val"], bottom=df_sum["Train_Aug"], label="Validation", color="#2E86AB")
    plt.bar(
        df_sum["ID"],
        df_sum["Test"],
        bottom=df_sum["Train_Aug"] + df_sum["Val"],
        label="Test (Độc lập)",
        color="#F18F01",
    )
    plt.xlabel("ID Lớp từ vựng (0 – 99)")
    plt.ylabel("Số lượng chuỗi mẫu (20 frames/chuỗi)")
    plt.title("Phân bố dữ liệu 100 lớp VSL sau tiền xử lý và tăng cường dữ liệu")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "g2_dataset_distribution_100.png", dpi=200)
    plt.close()

    print("\n=== HOÀN TẤT TIỀN XỬ LÝ 100 TỪ (G2.2) ===")
    print(f"Tổng số lớp: {len(sorted_labels)} | Video mẫu: {len(list(config.SAMPLE_VIDEOS_DIR.glob('*.mp4')))}")
    print(f"X_train: {X_train.shape} | X_val: {X_val.shape} | X_test: {X_test.shape}")
    print(f"Model MediaPipe: {config.HAND_LANDMARKER_PATH.exists()}")


if __name__ == "__main__":
    run_preprocessing()