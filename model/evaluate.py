"""
ReMotion - honest evaluation: leave one person out.

For every person: train on everyone else, test on that person. The model never
sees the test person during training, and no test data is used to pick epochs
or thresholds. This is how well ReMotion works for a NEW patient.

Three methods are compared on exactly the same folds:
    rule    two thresholds (knee depth, trunk lean), fitted on the training people
    1dcnn   our 1D-CNN (model/train_1dcnn.py), fixed number of epochs
    lstm    an LSTM on the same rep samples, as a deep learning comparison
    1dcnn_pre  the same 1D-CNN, but its conv layers start from the model pretrained
               on IntelliRehabDS (python -m model.pretrain) instead of random weights

Recordings must have the person in the file name (record with --person):
    data/raw/squat_<person>_<date>_<time>.csv
Files without a name count as their own "person" (one recording = one group).

From the ReMotion folder:
    python -m model.evaluate
    python -m model.evaluate --epochs 30 --report docs/person_eval.md
"""
import argparse
import glob
from collections import defaultdict
from pathlib import Path

import numpy as np

from model.dataset import CLASSES, load_session, make_rep_samples
from model.recorder import person_of

IDLE, CORRECT, INCORRECT, CHEAT = (CLASSES.index(c) for c in ("idle", "correct", "incorrect", "cheat"))


# ---------- grouping ----------

def group_by_person(pattern="data/raw/squat_*.csv"):
    """{person: [paths]} ; recordings without a person name become their own group."""
    groups = defaultdict(list)
    for path in sorted(glob.glob(pattern)):
        groups[person_of(path) or f"file:{Path(path).stem}"].append(path)
    return dict(groups)


def samples(paths):
    parts = [make_rep_samples(*load_session(p)) for p in paths]
    X = np.concatenate([x for x, _ in parts]) if parts else np.empty((0,))
    y = np.concatenate([y for _, y in parts]) if parts else np.empty((0,), dtype=int)
    return X, y


# ---------- metrics ----------

def confusion(y_true, y_pred, n=len(CLASSES)):
    m = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m


def per_class(m):
    """Precision, recall, F1 per class from a confusion matrix (rows = true)."""
    tp = np.diag(m).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(m.sum(0) > 0, tp / m.sum(0), 0.0)
        recall = np.where(m.sum(1) > 0, tp / m.sum(1), 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    return precision, recall, f1


def macro_f1(m):
    """Mean F1 over the classes that actually occur (true count > 0)."""
    _, _, f1 = per_class(m)
    present = m.sum(1) > 0
    return float(f1[present].mean()) if present.any() else 0.0


# ---------- rule baseline ----------

def rep_summary(X):
    """Per sample: deepest knee (deg) and largest trunk lean (deg)."""
    knees = X[:, :, :2] * 180.0
    knees = np.where(knees <= 1.0, np.nan, knees)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            knee_min = np.nanmin(knees.reshape(len(X), -1), axis=1)
    lean_max = np.nanmax(X[:, :, 2] * 180.0, axis=1)
    return np.nan_to_num(knee_min, nan=180.0), np.nan_to_num(lean_max, nan=0.0)


class RuleBaseline:
    """idle if barely bent, incorrect if not deep enough, cheat if leaning, else correct."""

    def fit(self, X, y):
        knee, lean = rep_summary(X)
        best = (-1.0, None)
        for t_idle in np.arange(130, 176, 5):
            for t_depth in np.arange(70, 151, 5):
                if t_depth >= t_idle:
                    continue
                for t_lean in np.arange(5, 71, 2.5):
                    pred = self._rule(knee, lean, t_idle, t_depth, t_lean)
                    score = macro_f1(confusion(y, pred))
                    if score > best[0]:
                        best = (score, (t_idle, t_depth, t_lean))
        self.t_idle, self.t_depth, self.t_lean = best[1]
        return self

    @staticmethod
    def _rule(knee, lean, t_idle, t_depth, t_lean):
        pred = np.full(len(knee), CORRECT)
        pred[lean > t_lean] = CHEAT
        pred[knee > t_depth] = INCORRECT
        pred[knee > t_idle] = IDLE
        return pred

    def predict(self, X):
        knee, lean = rep_summary(X)
        return self._rule(knee, lean, self.t_idle, self.t_depth, self.t_lean)

    def describe(self):
        return f"idle > {self.t_idle:.0f} deg, incorrect > {self.t_depth:.0f} deg, cheat lean > {self.t_lean:.1f} deg"


# ---------- deep models ----------

def build_lstm(window, features, classes=len(CLASSES)):
    import tensorflow as tf
    L = tf.keras.layers
    return tf.keras.Sequential([
        tf.keras.Input(shape=(window, features)),
        L.LSTM(64),
        L.Dropout(0.3),
        L.Dense(classes, activation="softmax"),
    ])


PRETRAINED = "model/saved_models/intellirehab_pretrained.keras"


def copy_pretrained(model, path=PRETRAINED):
    """Copy every layer except the last (the class layer) from the pretrained model."""
    import tensorflow as tf
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found: run  python -m model.pretrain  first")
    source = tf.keras.models.load_model(path)
    for target, src in zip(model.layers[:-1], source.layers[:-1]):
        target.set_weights(src.get_weights())
    return model


def train_network(kind, X, y, epochs=30, augment_copies=5, seed=42):
    """Train on the training people only; fixed epochs (no early stopping on test data)."""
    import tensorflow as tf
    from model.augment import augment_dataset
    from model.train_1dcnn import build_model, class_weights
    tf.keras.utils.set_random_seed(seed)
    Xa, ya = augment_dataset(X, y, copies=augment_copies, seed=seed)
    window, features = X.shape[1:]
    if kind == "lstm":
        model = build_lstm(window, features)
    else:
        model = build_model(window, features)
        if kind == "1dcnn_pre":
            copy_pretrained(model)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(Xa, ya, epochs=epochs, batch_size=32, class_weight=class_weights(ya), verbose=0)
    return model


# ---------- evaluation ----------

def evaluate(pattern="data/raw/squat_*.csv", methods=("rule", "1dcnn", "lstm"), epochs=30):
    groups = group_by_person(pattern)
    if len(groups) < 2:
        raise ValueError("Need recordings of at least 2 people (use --person when recording).")
    data = {p: samples(paths) for p, paths in groups.items()}
    results = {m: {"folds": [], "confusion": np.zeros((len(CLASSES),) * 2, dtype=int)} for m in methods}

    for test_person in groups:
        X_test, y_test = data[test_person]
        train = [data[p] for p in groups if p != test_person]
        X_train = np.concatenate([x for x, _ in train])
        y_train = np.concatenate([y for _, y in train])
        if len(y_test) == 0 or len(y_train) == 0:
            continue
        for method in methods:
            if method == "rule":
                rule = RuleBaseline().fit(X_train, y_train)
                pred, note = rule.predict(X_test), rule.describe()
            else:
                model = train_network(method, X_train, y_train, epochs=epochs)
                pred, note = model.predict(X_test, verbose=0).argmax(axis=1), ""
            m = confusion(y_test, pred)
            results[method]["confusion"] += m
            results[method]["folds"].append({
                "person": test_person, "n": int(len(y_test)),
                "accuracy": float((pred == y_test).mean()), "macro_f1": macro_f1(m), "note": note})
    return groups, results


def report(groups, results, epochs):
    """Markdown report with per-person and overall numbers."""
    lines = ["# Leave-one-person-out evaluation", "",
             f"People: {', '.join(f'{p} ({len(v)} recording(s))' for p, v in groups.items())}",
             f"Networks: {epochs} epochs, fixed (no early stopping on the test person), "
             "5x augmentation, class weights.", "",
             "## Overall (all test people together)", "",
             "| Method | Accuracy | Macro F1 |", "| --- | --- | --- |"]
    for method, r in results.items():
        m = r["confusion"]
        acc = np.trace(m) / m.sum() if m.sum() else 0.0
        lines.append(f"| {method} | {acc:.1%} | {macro_f1(m):.2f} |")
    lines += ["", "## Per test person", "", "| Method | Test person | Reps | Accuracy | Macro F1 |",
              "| --- | --- | --- | --- | --- |"]
    for method, r in results.items():
        for f in r["folds"]:
            lines.append(f"| {method} | {f['person']} | {f['n']} | {f['accuracy']:.1%} | {f['macro_f1']:.2f} |")
    for method, r in results.items():
        p, rc, f1 = per_class(r["confusion"])
        lines += ["", f"## {method}: per class", "", "| Class | Precision | Recall | F1 | True count |",
                  "| --- | --- | --- | --- | --- |"]
        for i, c in enumerate(CLASSES):
            lines.append(f"| {c} | {p[i]:.2f} | {rc[i]:.2f} | {f1[i]:.2f} | {r['confusion'][i].sum()} |")
        lines += ["", "Confusion (rows = true, columns = predicted):", "", "```",
                  "            " + " ".join(f"{c[:9]:>9s}" for c in CLASSES)]
        for name, row in zip(CLASSES, r["confusion"]):
            lines.append(f"{name:>10s}  " + " ".join(f"{v:9d}" for v in row))
        lines.append("```")
        notes = [f"{f['person']}: {f['note']}" for f in r["folds"] if f["note"]]
        if notes:
            lines += ["", "Rule thresholds fitted on the training people:", ""] + [f"- {n}" for n in notes]
    lines += ["", "## Limits", "",
              "- Every rep is resampled to 30 frames, so rep speed is lost: squats that are only "
              "'too fast' cannot be told apart from good ones by any of these methods.",
              "- Labels are acted by healthy volunteers, not patients."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/squat_*.csv")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--methods", nargs="+", default=["rule", "1dcnn", "lstm"],
                        help="add 1dcnn_pre after running python -m model.pretrain")
    parser.add_argument("--report", default="docs/person_eval.md")
    args = parser.parse_args()
    groups, results = evaluate(args.data, args.methods, args.epochs)
    text = report(groups, results, args.epochs)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(text)
    print(text)
    print(f"Saved {args.report}")
    from model.tracking import track
    metrics = {}
    for method, r in results.items():
        m = r["confusion"]
        metrics[f"{method}.accuracy"] = float(np.trace(m) / m.sum()) if m.sum() else 0.0
        metrics[f"{method}.macro_f1"] = macro_f1(m)
    track("leave-one-person-out", "evaluate", params={"data": args.data, "epochs": args.epochs,
          "methods": " ".join(args.methods), "people": len(groups)}, metrics=metrics, artifacts=[args.report])
