"""
ReMotion - pretrain the 1D-CNN on public rehab data (IntelliRehabDS).

The network learns "what a rehab movement looks like and when it is done badly"
from 29 other people (patients and healthy), before it ever sees our squats.
Task: 18 classes = 9 gestures x (correct / incorrect).

Honest check first: train on 80% of the subjects, test on the 20% it never saw.
Then train again on everyone and save the model; model/evaluate.py copies its
conv layers into the squat model ("1dcnn_pre") and compares it with training
from scratch on exactly the same leave-one-person-out folds.

From the ReMotion folder:
    python -m model.pretrain
"""
import argparse
import json
from pathlib import Path

import numpy as np

from model import intellirehab
from model.augment import jitter, scale, time_warp

SAVE_PATH = Path("model/saved_models/intellirehab_pretrained.keras")
N_CLASSES = len(intellirehab.GESTURES) * 2


def targets(gesture, correct):
    """gesture 0..8 and correct 0/1 -> one class 0..17."""
    return gesture * 2 + correct


def augment(X, y, copies=3, seed=0):
    """Time warp, scale and jitter. No mirroring: that would turn a left gesture into a right one."""
    rng = np.random.default_rng(seed)
    extra = [jitter(scale(time_warp(x, rng), rng), rng) for x in X for _ in range(copies)]
    return np.concatenate([X, np.stack(extra)]).astype(np.float32), np.concatenate([y, np.repeat(y, copies)])


def weights(y, n=N_CLASSES):
    counts = np.bincount(y, minlength=n)
    return {i: (len(y) / (np.count_nonzero(counts) * c) if c else 0.0) for i, c in enumerate(counts)}


def split_subjects(subject, test_fraction=0.2, seed=0):
    """Hold out whole people, never single reps of a person."""
    people = np.array(sorted(set(subject)))
    rng = np.random.default_rng(seed)
    test = set(rng.choice(people, size=max(1, round(len(people) * test_fraction)), replace=False))
    is_test = np.array([s in test for s in subject])
    return ~is_test, is_test


def train(X, y, epochs=30, seed=42):
    import tensorflow as tf
    from model.train_1dcnn import build_model
    tf.keras.utils.set_random_seed(seed)
    Xa, ya = augment(X, y, seed=seed)
    model = build_model(X.shape[1], X.shape[2], classes=N_CLASSES)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(Xa, ya, epochs=epochs, batch_size=64, class_weight=weights(ya), verbose=0)
    return model


def check(model, X, gesture, correct):
    """Accuracy on held-out people: gesture, and correct-vs-incorrect (balanced)."""
    pred = model.predict(X, verbose=0).argmax(axis=1)
    g_pred, c_pred = pred // 2, pred % 2
    recall_ok = float((c_pred[correct == 1] == 1).mean())
    recall_bad = float((c_pred[correct == 0] == 0).mean())
    return {"gesture_accuracy": float((g_pred == gesture).mean()),
            "correct_recall": recall_ok, "incorrect_recall": recall_bad,
            "balanced_accuracy": (recall_ok + recall_bad) / 2,
            "always_correct_baseline": 0.5}


def main(folder=intellirehab.DEFAULT_FOLDER, epochs=30):
    X, gesture, correct, subject = intellirehab.load(folder)
    y = targets(gesture, correct)
    print(f"IntelliRehabDS: {len(X)} reps, {len(set(subject))} people, {correct.mean():.0%} correct")

    train_mask, test_mask = split_subjects(subject)
    model = train(X[train_mask], y[train_mask], epochs)
    result = check(model, X[test_mask], gesture[test_mask], correct[test_mask])
    result["test_people"] = sorted(set(subject[test_mask]))
    print("Held-out people:", json.dumps(result, indent=2))

    model = train(X, y, epochs)                     # final model: everyone
    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(SAVE_PATH)
    SAVE_PATH.with_suffix(".json").write_text(json.dumps(
        {"source": "IntelliRehabDS (Miron et al. 2021), CC BY 4.0", "reps": int(len(X)),
         "people": len(set(subject)), "epochs": epochs, "held_out_check": result}, indent=2))
    print(f"Saved {SAVE_PATH}")
    from model.tracking import track
    track("intellirehab-pretrain", "pretrain", params={"epochs": epochs, "reps": len(X),
          "people": len(set(subject))}, metrics={k: v for k, v in result.items() if k != "test_people"},
          artifacts=[SAVE_PATH.with_suffix(".json")])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=intellirehab.DEFAULT_FOLDER)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    main(args.data, args.epochs)
