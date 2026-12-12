import json
import shutil
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report

from src import config, features


def augment_tilt_and_aspect(X_raw: np.ndarray, seed: int = 42) -> np.ndarray:
    """Mô phỏng độ nghiêng cổ tay (±10°) và sai khác tỉ lệ khung hình cho 50% mẫu Train."""
    rng = np.random.default_rng(seed)
    X_out = X_raw.copy()
    N, T, D = X_out.shape
    chosen = rng.choice(N, size=N // 2, replace=False)

    for idx in chosen:
        pts = X_out[idx].reshape(T, 42, 3)
        active = np.any(pts != 0.0, axis=-1, keepdims=True)

        angle = np.deg2rad(rng.uniform(-10.0, 10.0))
        ca, sa = np.cos(angle), np.sin(angle)
        y_scale = rng.uniform(0.92, 1.08)

        cx = pts[:, :, 0] - 0.5
        cy = (pts[:, :, 1] - 0.5) * y_scale
        rx = cx * ca - cy * sa + 0.5
        ry = cx * sa + cy * ca + 0.5

        pts[:, :, 0] = rx
        pts[:, :, 1] = ry
        X_out[idx] = np.where(active, pts, 0.0).reshape(T, D)

    return X_out.astype(np.float32)


def build_conv1d_bigru(input_shape, num_classes):
    inp = layers.Input(shape=input_shape)
    x = layers.GaussianNoise(0.03)(inp)
    x = layers.SpatialDropout1D(0.15)(x)

    x = layers.Conv1D(192, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Conv1D(192, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Bidirectional(layers.GRU(144, return_sequences=True))(x)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(0.35)(x)

    avg_p = layers.GlobalAveragePooling1D()(x)
    max_p = layers.GlobalMaxPooling1D()(x)
    x = layers.Concatenate()([avg_p, max_p])
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inp, out, name="Conv1D_BiGRU_HandInvariant")
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=[
            "accuracy",
            tf.keras.metrics.TopKCategoricalAccuracy(k=5, name="top5_acc"),
        ],
    )
    return model


def main():
    tf.keras.utils.set_random_seed(42)

    print("Đang nạp dữ liệu và tạo 378 đặc trưng Bất biến Khoảng cách & Vị trí...")
    X_train_raw = np.load(config.DATA_PROCESSED_DIR / "X_train.npy")
    y_train_idx = np.load(config.DATA_PROCESSED_DIR / "y_train.npy")
    X_val_raw = np.load(config.DATA_PROCESSED_DIR / "X_val.npy")
    y_val_idx = np.load(config.DATA_PROCESSED_DIR / "y_val.npy")
    X_test_raw = np.load(config.DATA_PROCESSED_DIR / "X_test.npy")
    y_test_idx = np.load(config.DATA_PROCESSED_DIR / "y_test.npy")

    X_train_raw = augment_tilt_and_aspect(X_train_raw)

    X_train = features.build_features_batch(X_train_raw)
    X_val = features.build_features_batch(X_val_raw)
    X_test = features.build_features_batch(X_test_raw)

    y_train = tf.keras.utils.to_categorical(y_train_idx, num_classes=config.NUM_CLASSES)
    y_val = tf.keras.utils.to_categorical(y_val_idx, num_classes=config.NUM_CLASSES)
    y_test = tf.keras.utils.to_categorical(y_test_idx, num_classes=config.NUM_CLASSES)

    model = build_conv1d_bigru((X_train.shape[1], X_train.shape[2]), config.NUM_CLASSES)
    ckpt_path = config.MODELS_DIR / "conv1d_bigru_invariant.keras"

    cb_list = [
        callbacks.ModelCheckpoint(
            filepath=str(ckpt_path), monitor="val_accuracy",
            save_best_only=True, mode="max", verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_accuracy", factor=0.5, patience=5,
            min_lr=1e-5, mode="max", verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy", patience=12, mode="max",
            restore_best_weights=True, verbose=1,
        ),
    ]

    t0 = time.time()
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=55, batch_size=64, callbacks=cb_list, verbose=1,
    )
    train_min = (time.time() - t0) / 60.0

    best_ckpt = tf.keras.models.load_model(ckpt_path)
    _, val_acc, val_top5 = best_ckpt.evaluate(X_val, y_val, verbose=0)
    _, test_acc, test_top5 = best_ckpt.evaluate(X_test, y_test, verbose=0)

    probs = best_ckpt.predict(X_test, batch_size=64, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    macro_f1 = f1_score(y_test_idx, y_pred, average="macro", zero_division=0)
    macro_prec = precision_score(y_test_idx, y_pred, average="macro", zero_division=0)
    macro_rec = recall_score(y_test_idx, y_pred, average="macro", zero_division=0)

    # Cập nhật làm mô hình mặc định cho Web Demo
    shutil.copy2(ckpt_path, config.MODELS_DIR / "best_model.keras")
    meta = {
        "best_model": "Conv1D_BiGRU (Hand-Invariant)",
        "num_classes": config.NUM_CLASSES,
        "sequence_length": config.SEQUENCE_LENGTH,
        "num_features": 378,
        "test_top1_acc": round(test_acc * 100, 2),
        "test_top5_acc": round(test_top5 * 100, 2),
    }
    with open(config.MODELS_DIR / "best_model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # Lưu kết quả đối chứng & báo cáo 100 lớp mới
    pd.DataFrame([{
        "Model": "Conv1D_BiGRU_HandInvariant",
        "Val_Top1_%": round(val_acc * 100, 2),
        "Test_Top1_%": round(test_acc * 100, 2),
        "Test_Top5_%": round(test_top5 * 100, 2),
        "Macro_Precision_%": round(macro_prec * 100, 2),
        "Macro_Recall_%": round(macro_rec * 100, 2),
        "Macro_F1_%": round(macro_f1 * 100, 2),
        "Train_Min": round(train_min, 2),
    }]).to_csv(config.RESULTS_DIR / "g3_hand_invariant_eval.csv", index=False, encoding="utf-8-sig")

    label_map = config.load_label_map()
    class_names = [label_map[str(i)]["gloss"] for i in range(config.NUM_CLASSES)]
    rep = classification_report(
        y_test_idx, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    pd.DataFrame(rep).transpose().to_csv(
        config.RESULTS_DIR / "g3_hand_invariant_report.csv", encoding="utf-8-sig"
    )

    print("\n=== KẾT QUẢ CONV1D_BIGRU BẤT BIẾN KHOẢNG CÁCH (CHỈ CẦN TAY) ===")
    print(f"Val  -> Top-1: {val_acc*100:.2f}% | Top-5: {val_top5*100:.2f}%")
    print(f"Test -> Top-1: {test_acc*100:.2f}% | Top-5: {test_top5*100:.2f}% | Macro F1: {macro_f1*100:.2f}%")
    print("Đã cập nhật models\\best_model.keras sẵn sàng cho Web Demo!")


if __name__ == "__main__":
    main()