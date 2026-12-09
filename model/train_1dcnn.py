"""
ReMotion - train the 1D-CNN rep classifier.

Input:  one sample per rep, resampled to (30 frames, 102 features) by model/dataset.py
Output: one of CLASSES = idle / correct / incorrect / cheat

The 1D convolutions slide along TIME, so the model learns movement patterns
such as "knee angle goes down and back up" or "trunk suddenly tilts".

Validation:
  Windows overlap, so a random split would put almost identical windows in both
  train and validation and give a fake, too-high accuracy. When there are at least
  two recordings we hold out whole recordings instead. With only one recording we
  fall back to a time split (first 80% train, last 20% validation).

Run from the ReMotion folder:  python -m model.train_1dcnn
"""
import glob
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from model.augment import augment_dataset
from model.dataset import CLASSES, NUM_FEATURES, REP_SIZE, load_session, make_rep_samples

WINDOW = REP_SIZE   # every rep is resampled to this many frames
SAVE_DIR = Path("model/saved_models")


def build_model(window=WINDOW, features=NUM_FEATURES, classes=len(CLASSES)):
    """
    Small 1D-CNN: two conv blocks, then global pooling and a softmax.

    Each block is Conv -> BatchNorm -> ReLU. With BatchNorm before ReLU the
    converter folds BatchNorm into the convolution weights. With BatchNorm after
    ReLU it stays as separate MUL/ADD steps, and those gave wrong answers on the
    Coral Edge TPU (see experiments/coral_sanity.py: b_conv_relu_bn and f_full_ours
    fail, g_full_bn_before_relu matches the CPU exactly).
    """
    L = tf.keras.layers
    return tf.keras.Sequential([
        tf.keras.Input(shape=(window, features)),
        L.Conv1D(64, kernel_size=5, padding="same"),
        L.BatchNormalization(),
        L.ReLU(),
        L.MaxPooling1D(2),
        L.Conv1D(64, kernel_size=3, padding="same"),
        L.BatchNormalization(),
        L.ReLU(),
        L.GlobalAveragePooling1D(),
        L.Dropout(0.3),
        L.Dense(classes, activation="softmax"),
    ])


def split_sessions(pattern="data/raw/squat_*.csv", val_fraction=0.2):
    """Return (X_train, y_train, X_val, y_val) without leaking near-duplicate windows."""
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No recordings match {pattern}. Record some sessions first.")

    sessions = [load_session(p) for p in paths]

    if len(paths) >= 2:
        n_val = max(1, round(len(paths) * val_fraction))
        train, val = sessions[:-n_val], sessions[-n_val:]
        print(f"Holding out {n_val} of {len(paths)} recordings for validation.")
    else:
        feats, labels = sessions[0]
        cut = int(len(labels) * (1 - val_fraction))
        train, val = [(feats[:cut], labels[:cut])], [(feats[cut:], labels[cut:])]
        print("Only one recording: using a time split. Record more sessions for a fair score.")

    def windows(parts):
        out = [make_rep_samples(f, l) for f, l in parts]
        return np.concatenate([x for x, _ in out]), np.concatenate([y for _, y in out])

    return (*windows(train), *windows(val))


def class_weights(y):
    """Give rarer classes more weight so the model does not just predict the common one."""
    counts = np.bincount(y, minlength=len(CLASSES))
    present = counts > 0
    weights = np.zeros(len(CLASSES))
    weights[present] = len(y) / (present.sum() * counts[present])
    return {i: float(w) for i, w in enumerate(weights)}


def confusion(y_true, y_pred):
    """Rows = true class, columns = predicted class."""
    m = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m


def main(epochs=40, pattern="data/raw/squat_*.csv", augment_copies=5):
    tf.keras.utils.set_random_seed(42)
    X_train, y_train, X_val, y_val = split_sessions(pattern)
    real = len(y_train)
    X_train, y_train = augment_dataset(X_train, y_train, copies=augment_copies)
    print(f"Train samples: {real} real + {len(y_train) - real} augmented"
          f"   Validation samples: {len(y_val)} (real only)")
    if len(y_train) == 0 or len(y_val) == 0:
        raise ValueError("Not enough labelled reps. Record more sessions.")

    model = build_model()
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=epochs,
              batch_size=32, class_weight=class_weights(y_train), verbose=2,
              callbacks=[tf.keras.callbacks.EarlyStopping(
                  patience=8, restore_best_weights=True, monitor="val_accuracy")])

    pred = model.predict(X_val, verbose=0).argmax(axis=1)
    acc = float((pred == y_val).mean())
    print(f"\nValidation accuracy: {acc:.1%}")
    print("Confusion matrix (rows = true, columns = predicted):")
    print("            " + " ".join(f"{c[:9]:>9s}" for c in CLASSES))
    for name, row in zip(CLASSES, confusion(y_val, pred)):
        print(f"{name:>10s}  " + " ".join(f"{v:9d}" for v in row))

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    model.save(SAVE_DIR / "remotion_1dcnn.keras")
    (SAVE_DIR / "remotion_1dcnn.json").write_text(json.dumps(
        {"classes": CLASSES, "window": WINDOW, "features": NUM_FEATURES,
         "val_accuracy": acc}, indent=2))
    print(f"\nSaved model to {SAVE_DIR / 'remotion_1dcnn.keras'}")
    from model.tracking import track
    track("1dcnn-classifier", "train", params={"epochs": epochs, "data": pattern,
          "augment_copies": augment_copies, "train_real": real, "val": len(y_val)},
          metrics={"val_accuracy": acc}, artifacts=[SAVE_DIR / "remotion_1dcnn.json"])
    return acc


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/squat_*.csv",
                        help='recordings to train on (quote the pattern)')
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    main(epochs=args.epochs, pattern=args.data)
