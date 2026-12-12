import json
import shutil
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

from src import config, features


def compile_model(model: tf.keras.Model, lr: float = 1e-3):
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=[
            "accuracy",
            tf.keras.metrics.TopKCategoricalAccuracy(k=5, name="top5_acc"),
        ],
    )
    return model


def build_optimized_lstm(input_shape, num_classes):
    inp = layers.Input(shape=input_shape)
    x = layers.GaussianNoise(0.02)(inp)
    x = layers.SpatialDropout1D(0.15)(x)
    x = layers.LSTM(160, return_sequences=True)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.LSTM(160, return_sequences=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(192, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    return compile_model(models.Model(inp, out, name="Optimized_LSTM"))


def build_bilstm_attention(input_shape, num_classes):
    inp = layers.Input(shape=input_shape)
    x = layers.GaussianNoise(0.02)(inp)
    x = layers.SpatialDropout1D(0.15)(x)
    x = layers.Dense(192, activation="relu")(x)
    x = layers.LayerNormalization()(x)

    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(0.3)(x)

    attn = layers.MultiHeadAttention(num_heads=4, key_dim=64, dropout=0.2)(x, x)
    x = layers.Add()([x, attn])
    x = layers.LayerNormalization()(x)

    avg_p = layers.GlobalAveragePooling1D()(x)
    max_p = layers.GlobalMaxPooling1D()(x)
    x = layers.Concatenate()([avg_p, max_p])
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    return compile_model(models.Model(inp, out, name="BiLSTM_Attention"))


def build_conv1d_bigru(input_shape, num_classes):
    inp = layers.Input(shape=input_shape)
    x = layers.GaussianNoise(0.02)(inp)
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
    return compile_model(models.Model(inp, out, name="Conv1D_BiGRU"))


def measure_inference_ms(model, sample_input, runs=50) -> float:
    _ = model(sample_input, training=False)
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(sample_input, training=False)
    return (time.perf_counter() - t0) / runs * 1000.0


def main():
    tf.keras.utils.set_random_seed(42)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Đang nạp dữ liệu và trích xuất 378 đặc trưng (Vị trí + Cổ tay + Vận tốc)...")
    X_train_raw = np.load(config.DATA_PROCESSED_DIR / "X_train.npy")
    y_train_idx = np.load(config.DATA_PROCESSED_DIR / "y_train.npy")
    X_val_raw = np.load(config.DATA_PROCESSED_DIR / "X_val.npy")
    y_val_idx = np.load(config.DATA_PROCESSED_DIR / "y_val.npy")
    X_test_raw = np.load(config.DATA_PROCESSED_DIR / "X_test.npy")
    y_test_idx = np.load(config.DATA_PROCESSED_DIR / "y_test.npy")

    X_train = features.build_features_batch(X_train_raw)
    X_val = features.build_features_batch(X_val_raw)
    X_test = features.build_features_batch(X_test_raw)

    y_train = tf.keras.utils.to_categorical(y_train_idx, num_classes=config.NUM_CLASSES)
    y_val = tf.keras.utils.to_categorical(y_val_idx, num_classes=config.NUM_CLASSES)
    y_test = tf.keras.utils.to_categorical(y_test_idx, num_classes=config.NUM_CLASSES)

    print(f"X_train: {X_train.shape} | X_val: {X_val.shape} | X_test: {X_test.shape}")
    input_shape = (X_train.shape[1], X_train.shape[2])

    experiments = [
        ("Optimized_LSTM", build_optimized_lstm),
        ("BiLSTM_Attention", build_bilstm_attention),
        ("Conv1D_BiGRU", build_conv1d_bigru),
    ]

    summary_rows = []
    histories = {}
    best_model_name = None
    best_test_acc = -1.0
    best_probs = None

    for name, builder in experiments:
        print(f"\n================ HUẤN LUYỆN: {name} ================")
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)

        model = builder(input_shape, config.NUM_CLASSES)
        ckpt_path = config.MODELS_DIR / f"{name.lower()}.keras"

        cb_list = [
            callbacks.ModelCheckpoint(
                filepath=str(ckpt_path),
                monitor="val_accuracy",
                save_best_only=True,
                mode="max",
                verbose=1,
            ),
            callbacks.ReduceLROnPlateau(
                monitor="val_accuracy",
                factor=0.5,
                patience=5,
                min_lr=1e-5,
                mode="max",
                verbose=1,
            ),
            callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=12,
                mode="max",
                restore_best_weights=True,
                verbose=1,
            ),
        ]

        t0 = time.time()
        hist = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=55,
            batch_size=64,
            callbacks=cb_list,
            verbose=1,
        )
        train_min = (time.time() - t0) / 60.0
        histories[name] = hist.history

        best_ckpt = tf.keras.models.load_model(ckpt_path)
        val_loss, val_acc, val_top5 = best_ckpt.evaluate(X_val, y_val, verbose=0)
        test_loss, test_acc, test_top5 = best_ckpt.evaluate(X_test, y_test, verbose=0)

        probs = best_ckpt.predict(X_test, batch_size=64, verbose=0)
        y_pred = np.argmax(probs, axis=1)

        macro_f1 = f1_score(y_test_idx, y_pred, average="macro", zero_division=0)
        macro_prec = precision_score(y_test_idx, y_pred, average="macro", zero_division=0)
        macro_rec = recall_score(y_test_idx, y_pred, average="macro", zero_division=0)
        inf_ms = measure_inference_ms(best_ckpt, X_test[:1])

        row = {
            "Model": name,
            "Features": 378,
            "Params": int(best_ckpt.count_params()),
            "Val_Top1_%": round(val_acc * 100, 2),
            "Test_Top1_%": round(test_acc * 100, 2),
            "Test_Top5_%": round(test_top5 * 100, 2),
            "Macro_Precision_%": round(macro_prec * 100, 2),
            "Macro_Recall_%": round(macro_rec * 100, 2),
            "Macro_F1_%": round(macro_f1 * 100, 2),
            "Inference_ms": round(inf_ms, 2),
            "Train_Min": round(train_min, 2),
        }
        summary_rows.append(row)
        print(
            f">>> [{name}] Test Top-1: {row['Test_Top1_%']}% | Top-5: {row['Test_Top5_%']}% "
            f"| Macro F1: {row['Macro_F1_%']}% | {row['Inference_ms']} ms/seq"
        )

        pd.DataFrame(summary_rows).to_csv(
            config.RESULTS_DIR / "g3_model_comparison.csv",
            index=False,
            encoding="utf-8-sig",
        )

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_model_name = name
            best_probs = probs
            shutil.copy2(ckpt_path, config.MODELS_DIR / "best_model.keras")

    best_meta = {
        "best_model": best_model_name,
        "num_classes": config.NUM_CLASSES,
        "sequence_length": config.SEQUENCE_LENGTH,
        "num_features": 378,
        "test_top1_acc": round(best_test_acc * 100, 2),
    }
    with open(config.MODELS_DIR / "best_model_meta.json", "w", encoding="utf-8") as f:
        json.dump(best_meta, f, ensure_ascii=False, indent=2)

    label_map = config.load_label_map()
    class_names = [label_map[str(i)]["gloss"] for i in range(config.NUM_CLASSES)]
    y_pred_best = np.argmax(best_probs, axis=1)

    rep_dict = classification_report(
        y_test_idx, y_pred_best, target_names=class_names, output_dict=True, zero_division=0
    )
    pd.DataFrame(rep_dict).transpose().to_csv(
        config.RESULTS_DIR / "g3_best_classification_report.csv", encoding="utf-8-sig"
    )

    cm = confusion_matrix(y_test_idx, y_pred_best)
    confused = []
    for i in range(config.NUM_CLASSES):
        for j in range(config.NUM_CLASSES):
            if i != j and cm[i, j] > 0:
                confused.append(
                    {
                        "True_Gloss": class_names[i],
                        "Pred_Gloss": class_names[j],
                        "Count": int(cm[i, j]),
                    }
                )
    if confused:
        pd.DataFrame(confused).sort_values("Count", ascending=False).head(20).to_csv(
            config.RESULTS_DIR / "g3_top_confused_pairs.csv",
            index=False,
            encoding="utf-8-sig",
        )

    df_cmp = pd.DataFrame(summary_rows)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    x = np.arange(len(df_cmp))
    w = 0.25
    axes[0].bar(x - w, df_cmp["Test_Top1_%"], width=w, label="Test Top-1 (%)", color="#1B365D")
    axes[0].bar(x, df_cmp["Macro_F1_%"], width=w, label="Macro F1 (%)", color="#2E86AB")
    axes[0].bar(x + w, df_cmp["Test_Top5_%"], width=w, label="Test Top-5 (%)", color="#F18F01")
    axes[0].axhline(67.72, color="red", linestyle="--", label="Baseline LSTM (67.72%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_cmp["Model"])
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Phần trăm (%)")
    axes[0].set_title("So sánh hiệu năng 3 kiến trúc trên 100 từ VSL")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    for name, h in histories.items():
        axes[1].plot(h["val_accuracy"], label=f"{name} (Val Acc)", linewidth=2)
    axes[1].set_title("Đường cong hội tụ Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Accuracy")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "g3_model_comparison.png", dpi=200)
    plt.close()

    print("\n================ TỔNG KẾT SO SÁNH 3 MÔ HÌNH (G3.1 & G3.2) ================")
    print(df_cmp.to_string(index=False))
    print(
        f"\nMô hình tốt nhất: {best_model_name} (Test Top-1: {best_test_acc*100:.2f}%) "
        f"-> Đã lưu models\\best_model.keras"
    )


if __name__ == "__main__":
    main()