import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

from src import config


def build_baseline_lstm(input_shape, num_classes):
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Masking(mask_value=0.0),
            layers.LSTM(128, return_sequences=True),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.LSTM(128, return_sequences=False),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="Baseline_LSTM_100",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5_acc"),
        ],
    )
    return model


def main():
    tf.keras.utils.set_random_seed(42)

    X_train = np.load(config.DATA_PROCESSED_DIR / "X_train.npy")
    y_train = np.load(config.DATA_PROCESSED_DIR / "y_train.npy")
    X_val = np.load(config.DATA_PROCESSED_DIR / "X_val.npy")
    y_val = np.load(config.DATA_PROCESSED_DIR / "y_val.npy")
    X_test = np.load(config.DATA_PROCESSED_DIR / "X_test.npy")
    y_test = np.load(config.DATA_PROCESSED_DIR / "y_test.npy")

    model = build_baseline_lstm(
        input_shape=(config.SEQUENCE_LENGTH, config.NUM_FEATURES),
        num_classes=config.NUM_CLASSES,
    )
    model.summary()

    ckpt_path = config.MODELS_DIR / "baseline_lstm.keras"
    cb_list = [
        callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-5,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=60,
        batch_size=64,
        callbacks=cb_list,
        verbose=1,
    )

    val_loss, val_acc, val_top5 = model.evaluate(X_val, y_val, verbose=0)
    test_loss, test_acc, test_top5 = model.evaluate(X_test, y_test, verbose=0)

    hist_df = pd.DataFrame(history.history)
    hist_df.to_csv(config.RESULTS_DIR / "g2_baseline_history.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(hist_df["accuracy"], label="Train Acc", linewidth=2)
    axes[0].plot(hist_df["val_accuracy"], label="Val Acc", linewidth=2)
    axes[0].set_title("Baseline LSTM (100 từ) — Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(hist_df["loss"], label="Train Loss", linewidth=2)
    axes[1].plot(hist_df["val_loss"], label="Val Loss", linewidth=2)
    axes[1].set_title("Baseline LSTM (100 từ) — Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "g2_baseline_curves.png", dpi=200)
    plt.close()

    print("\n=== KẾT QUẢ MÔ HÌNH BASELINE LSTM 100 TỪ (G2.3) ===")
    print(f"Val  -> Top-1 Acc: {val_acc*100:.2f}% | Top-5 Acc: {val_top5*100:.2f}% | Loss: {val_loss:.4f}")
    print(f"Test -> Top-1 Acc: {test_acc*100:.2f}% | Top-5 Acc: {test_top5*100:.2f}% | Loss: {test_loss:.4f}")


if __name__ == "__main__":
    main()