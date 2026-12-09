"""
ReMotion - does "compare with the physio's reference reps" work, and for exercises
the model has never seen?

Protocol (the way ReMotion is used in the clinic): for each person and exercise,
the first 3 CORRECT reps are the reference (recorded with the physio). Every later
rep is scored by its distance to the nearest reference rep. A good scorer gives
incorrect reps larger distances than correct reps.

Methods
    euclid   plain distance between the raw 30-frame reps (no learning)
    dtw      dynamic time warping on the raw reps (classic template matching)
    ce       embedding from a classifier trained with cross-entropy (model/pretrain.py)
    supcon   embedding trained with supervised contrastive loss (model/embedding.py)

Test sets
    seen     IntelliRehabDS, people never seen in training (5 folds by person)
    unseen   same, but the test EXERCISE is also left out of training
    ours     OUR recordings, per exercise (squat, arm raise, ...): none of us was
             ever in training, and the threshold comes from IntelliRehabDS only

Metrics: AUC (1.0 = every incorrect rep scored above every correct one, 0.5 = chance)
with a 95% bootstrap interval over (person, exercise) groups, and balanced accuracy
using a distance threshold fitted on the TRAINING people only.

From the ReMotion folder (takes about 15-20 minutes):
    python -m model.template_eval
    python -m model.template_eval --skip-public     # only our recordings, about a minute
"""
import argparse
import json
from pathlib import Path

import numpy as np

from model import intellirehab
from model.embedding import ENCODER_PATH, embed, export_tflite, load_encoder, nearest_distance, train_encoder
from model.pretrain import targets

REF_REPS = 3
GESTURE_GROUPS = [[0, 1], [2, 3], [4, 5], [6], [7, 8]]   # left/right versions stay together
METHODS = ["euclid", "dtw", "ce", "supcon"]


# ---------- distances ----------

def dtw(a, b, band=6):
    """Dynamic time warping distance between two [frames, features] reps (Sakoe-Chiba band)."""
    n, m = len(a), len(b)
    cost = np.linalg.norm(a[:, None] - b[None], axis=2)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            D[i, j] = cost[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return D[n, m]


def raw_distance(test, reference, kind):
    """Nearest-reference distance on raw reps, 'euclid' or 'dtw'."""
    fn = dtw if kind == "dtw" else (lambda a, b: float(np.linalg.norm(a - b)))
    return np.array([min(fn(t, r) for r in reference) for t in test])


# ---------- protocol ----------

def reference_groups(keys, order, is_correct, ref_reps=REF_REPS):
    """
    For every group (person + exercise): the first ref_reps correct reps are the reference,
    all later reps are tests. Groups without enough correct reps or without any bad rep are
    skipped (AUC needs both). Returns a list of (reference_idx, test_idx).
    """
    out = []
    for key in sorted(set(keys)):
        idx = np.where(keys == key)[0]
        idx = idx[np.argsort(order[idx], kind="stable")]
        good = idx[is_correct[idx]]
        if len(good) <= ref_reps:
            continue
        ref = good[:ref_reps]
        test = np.setdiff1d(idx, ref)
        if (~is_correct[test]).any():
            out.append((ref, test))
    return out


def score_groups(groups, X=None, Z=None, kind="emb"):
    """Distances and bad-rep flags for every test rep of every group."""
    scores, group_id = [], []
    for g, (ref, test) in enumerate(groups):
        d = nearest_distance(Z[test], Z[ref]) if kind == "emb" else raw_distance(X[test], X[ref], kind)
        scores.append(d)
        group_id.append(np.full(len(test), g))
    return (np.concatenate(scores), np.concatenate(group_id)) if scores else (np.empty(0), np.empty(0))


# ---------- metrics ----------

def auc(score, is_bad):
    """Probability that a random bad rep gets a higher score than a random good rep."""
    pos, neg = score[is_bad], score[~is_bad]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))


def bootstrap_auc(score, is_bad, group, runs=1000, seed=0):
    """95% interval: resample whole (person, exercise) groups, not single reps."""
    rng = np.random.default_rng(seed)
    ids = np.unique(group)
    values = []
    for _ in range(runs):
        pick = rng.choice(ids, len(ids), replace=True)
        rows = np.concatenate([np.where(group == i)[0] for i in pick])
        values.append(auc(score[rows], is_bad[rows]))
    values = np.array(values)[~np.isnan(values)]
    return (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))) if len(values) else (np.nan, np.nan)


def fit_threshold(score, is_bad):
    """Distance threshold with the best balanced accuracy (bad if distance > threshold)."""
    best = (-1.0, float(np.median(score)) if len(score) else 0.0)
    for t in np.unique(score):
        ba = balanced_accuracy(score > t, is_bad)
        if ba > best[0]:
            best = (ba, float(t))
    return best[1]


def balanced_accuracy(pred_bad, is_bad):
    good_ok = np.mean(~pred_bad[~is_bad]) if (~is_bad).any() else np.nan
    bad_ok = np.mean(pred_bad[is_bad]) if is_bad.any() else np.nan
    return float(np.nanmean([good_ok, bad_ok]))


# ---------- IntelliRehabDS cross-validation ----------

def classifier_encoder(X, y, epochs):
    """'ce': the 18-class classifier from model/pretrain.py, cut before its softmax."""
    import tensorflow as tf
    from model.pretrain import train
    model = train(X, y, epochs)
    return tf.keras.Model(model.inputs, model.layers[-3].output)


def crossval(data, methods, unseen, epochs, folds=5, seed=0):
    """Scores for every method on held-out people (and, if unseen, held-out exercises)."""
    X, gesture, correct, subject = data["X"], data["gesture"], data["correct"], data["subject"]
    keys = np.char.add(np.char.add(subject.astype(str), "_g"), gesture.astype(str))
    order = np.char.add(data["session"].astype(str), np.char.zfill(data["rep"].astype(str), 4))
    is_correct = correct == 1
    people = np.array(sorted(set(subject)))
    fold_people = np.array_split(np.random.default_rng(seed).permutation(people), folds)

    out = {m: {"score": [], "bad": [], "group": [], "pred_bad": []} for m in methods}
    group_offset = 0
    for k, test_people in enumerate(fold_people):
        test_rows = np.isin(subject, test_people)
        train_rows = ~test_rows
        if unseen:
            held = np.isin(gesture, GESTURE_GROUPS[k % len(GESTURE_GROUPS)])
            test_rows &= held
            train_rows &= ~held
        test_groups = reference_groups(np.where(test_rows, keys, ""), order, is_correct)
        test_groups = [(r, t) for r, t in test_groups if test_rows[r[0]]]
        train_groups = [(r, t) for r, t in reference_groups(np.where(train_rows, keys, ""), order, is_correct)
                        if train_rows[r[0]]]
        if not test_groups:
            continue
        for method in methods:
            if method in ("euclid", "dtw"):
                Z, kind = None, method
            else:
                y = targets(gesture[train_rows], correct[train_rows])
                encoder = (train_encoder(X[train_rows], y, epochs=epochs) if method == "supcon"
                           else classifier_encoder(X[train_rows], y, epochs))
                Z, kind = embed(encoder, X), "emb"
            tr_score, _ = score_groups(train_groups, X, Z, kind)
            tr_bad = np.concatenate([~is_correct[t] for _, t in train_groups])
            threshold = fit_threshold(tr_score, tr_bad)
            score, group = score_groups(test_groups, X, Z, kind)
            bad = np.concatenate([~is_correct[t] for _, t in test_groups])
            r = out[method]
            r["score"].append(score); r["bad"].append(bad); r["group"].append(group + group_offset)
            r["pred_bad"].append(score > threshold)
        group_offset += len(test_groups)
    return {m: {k: np.concatenate(v) for k, v in r.items()} for m, r in out.items() if r["score"]}


# ---------- our recordings (any exercise) ----------

def our_scores(pattern, exercise, methods, encoder, threshold):
    """
    Self-reference test on our own recordings of one exercise, with the final
    IntelliRehabDS encoder: per person, the first 3 correct reps are the reference.
    Reps are cut exactly like the live game does (model/session_reps.py).
    """
    from model.evaluate import group_by_person
    from model.recorder import exercise_of
    from model.session_reps import session_reps
    X, label, person, order = [], [], [], []
    for name, paths in group_by_person(pattern).items():
        n = 0
        for path in sorted(paths):                       # file names end with the date: time order
            if exercise_of(path) != exercise:
                continue
            for rep in session_reps(path, exercise):
                if rep.label == "idle":
                    continue
                X.append(rep.sample); label.append(rep.label); person.append(name); order.append(n)
                n += 1
    if not X:
        return {}, {}
    X, label, person, order = np.stack(X), np.array(label), np.array(person), np.array(order)
    is_correct = label == "correct"
    test_groups = reference_groups(person, order, is_correct)
    if not test_groups:
        return {}, {}
    out = {}
    for method in methods:
        if method == "ce":
            continue                                       # only the final supcon encoder is saved
        if method == "supcon":
            if encoder is None:
                continue
            score, group = score_groups(test_groups, X, encoder(X), "emb")
        else:
            score, group = score_groups(test_groups, X, None, method)
        bad = np.concatenate([~is_correct[t] for _, t in test_groups])
        pred = score > threshold if method == "supcon" else np.zeros(len(score), bool)
        out[method] = {"score": score, "bad": bad, "group": group, "pred_bad": pred}
    counts = {p: {c: int(((person == p) & (label == c)).sum()) for c in ("correct", "incorrect", "cheat")}
              for p in sorted(set(person))}
    return out, counts


# ---------- report ----------

def table(results, with_ba=True):
    lines = ["| Method | AUC | 95% interval | Balanced accuracy | Test reps (bad) |",
             "| --- | --- | --- | --- | --- |"]
    for method, r in results.items():
        a = auc(r["score"], r["bad"])
        lo, hi = bootstrap_auc(r["score"], r["bad"], r["group"])
        ba = f"{balanced_accuracy(r['pred_bad'], r['bad']):.2f}" if with_ba(method) else "-"
        lines.append(f"| {method} | {a:.2f} | {lo:.2f}-{hi:.2f} | {ba} | {len(r['bad'])} ({int(r['bad'].sum())}) |")
    return lines


def section_metrics(results, prefix, with_ba):
    out = {}
    for method, r in results.items():
        out[f"{prefix}.{method}.auc"] = auc(r["score"], r["bad"])
        if with_ba(method):
            out[f"{prefix}.{method}.balanced_accuracy"] = balanced_accuracy(r["pred_bad"], r["bad"])
    return out


def main(folder, pattern, methods, epochs, report_path, skip_public=False):
    lines = ["# Reference-rep judging (physio shows 3 correct reps, ReMotion compares)", ""]
    threshold = None
    metrics = {}
    if not skip_public:
        data = intellirehab.load_table(folder)
        lines += [f"IntelliRehabDS: {len(data['X'])} reps, {len(set(data['subject']))} people. "
                  f"First {REF_REPS} correct reps of each person and exercise = reference.", ""]
        for unseen in (False, True):
            title = "Unseen exercises (exercise left out of training)" if unseen else "Seen exercises, unseen people"
            print(f"Running: {title}")
            res = crossval(data, methods, unseen, epochs)
            lines += [f"## {title}", ""] + table(res, lambda m: True) + [""]
            metrics.update(section_metrics(res, "unseen_exercise" if unseen else "seen_exercise", lambda m: True))

        # Final encoder + threshold for live use: everyone in IntelliRehabDS
        if "supcon" in methods:
            keys = np.char.add(data["subject"].astype(str), np.char.add("_g", data["gesture"].astype(str)))
            order = np.char.add(data["session"].astype(str), np.char.zfill(data["rep"].astype(str), 4))
            is_correct = data["correct"] == 1
            encoder = train_encoder(data["X"], targets(data["gesture"], data["correct"]), epochs=epochs)
            encoder.save(ENCODER_PATH)
            export_tflite(encoder)
            groups = reference_groups(keys, order, is_correct)
            score, _ = score_groups(groups, data["X"], embed(encoder, data["X"]), "emb")
            threshold = fit_threshold(score, np.concatenate([~is_correct[t] for _, t in groups]))
            ENCODER_PATH.with_suffix(".json").write_text(json.dumps(
                {"trained_on": "IntelliRehabDS (Miron et al. 2021), CC BY 4.0", "reps": int(len(data["X"])),
                 "people": len(set(data["subject"])), "epochs": epochs, "loss": "supervised contrastive",
                 "reference_reps": REF_REPS, "threshold": threshold}, indent=2))
            print(f"Saved {ENCODER_PATH} (threshold {threshold:.3f})")
    else:
        lines += ["(IntelliRehabDS part skipped: --skip-public; saved encoder and threshold used.)", ""]

    from model.embedding import Encoder
    from model.recorder import exercise_of
    from therapy.exercises import EXERCISES
    encoder = Encoder() if Path(ENCODER_PATH).exists() else None
    if threshold is None and encoder is not None:
        threshold = encoder.threshold
    import glob
    exercises = sorted({exercise_of(p) for p in glob.glob(pattern)} - {None})
    for exercise in exercises:
        ours, counts = our_scores(pattern, exercise, methods, encoder, threshold or 0.0)
        if not ours:
            continue
        lines += [f"## Our recordings: {EXERCISES[exercise].name} (people and camera new to the encoder)", "",
                  "Bad = incorrect or cheat. Threshold for supcon fitted on IntelliRehabDS only.", ""]
        lines += table(ours, lambda m: m == "supcon") + [""]
        metrics.update(section_metrics(ours, f"ours.{exercise}", lambda m: m == "supcon"))
        lines += ["Reps per person: " + ", ".join(f"{p} {c}" for p, c in counts.items()), ""]
    lines += ["## Limits", "",
              "- AUC is threshold-free; balanced accuracy depends on one global distance threshold.",
              "- The reference is the person's own first correct reps (done with the physio), "
              "so ReMotion checks consistency with that, not an absolute standard.",
              "- IntelliRehabDS uses Kinect; our recordings use MediaPipe on the OAK-D.",
              "- With few people the 95% intervals are wide; treat them as rough."]
    text = "\n".join(lines) + "\n"
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(text)
    print(text)
    print(f"Saved {report_path}")
    from model.tracking import track
    if threshold is not None:
        metrics["threshold"] = threshold
    track("reference-judging", "template_eval", params={"methods": " ".join(methods), "epochs": epochs,
          "reference_reps": REF_REPS, "skip_public": skip_public, "ours": pattern},
          metrics=metrics, artifacts=[report_path, ENCODER_PATH.with_suffix(".json")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=intellirehab.DEFAULT_FOLDER)
    parser.add_argument("--ours", default="data/raw/*.csv", help="our recordings (any exercise)")
    parser.add_argument("--skip-public", action="store_true",
                        help="only our recordings, with the saved encoder (fast, about a minute)")
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--report", default="docs/template_eval.md")
    args = parser.parse_args()
    main(args.data, args.ours, args.methods, args.epochs, args.report, args.skip_public)
