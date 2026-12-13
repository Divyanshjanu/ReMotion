"""
ReMotion - the model logic behind the API, without any web code.

    judge_rep(...)      one rep (30 frames x 102 features) against reference reps
    analyze_session(...) a whole recorded session (CSV from experiments/record_session.py):
                        cut into reps exactly like the live game, then each rep judged

Both use the same pieces as the live game on the Pi: RepSegmenter, the rep encoder
(Keras if TensorFlow is installed, else its TFLite copy), CheatCheck and the
exercise's range-of-motion target.
"""
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from model.dataset import NUM_FEATURES, REP_SIZE
from model.reference import Reference, RepJudge, load_reference
from therapy.exercises import EXERCISES, get_exercise

REF_REPS = 3


class InputError(ValueError):
    """Bad input from a caller (the API turns it into HTTP 400)."""


@lru_cache(maxsize=1)
def get_encoder():
    """The rep encoder, loaded once per process."""
    from model.embedding import Encoder
    return Encoder()


def encoder_info(encoder=None):
    encoder = encoder or get_encoder()
    backend = "keras" if getattr(encoder, "keras", None) is not None else "tflite"
    return {"backend": backend, "threshold": round(float(encoder.threshold), 4)}


def as_reps(data, name):
    """List of reps -> array [n, 30, 102]; clear errors for wrong shapes or values."""
    try:
        arr = np.asarray(data, dtype=np.float32)
    except (TypeError, ValueError):
        raise InputError(f"{name}: must be numbers")
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3 or arr.shape[1:] != (REP_SIZE, NUM_FEATURES):
        raise InputError(f"{name}: each rep must be {REP_SIZE} frames x {NUM_FEATURES} features, "
                         f"got shape {list(arr.shape)}")
    if not np.all(np.isfinite(arr)):
        raise InputError(f"{name}: contains NaN or infinite values")
    return arr


def check_exercise(key):
    if key not in EXERCISES:
        raise InputError(f"unknown exercise '{key}', use one of {sorted(EXERCISES)}")
    return get_exercise(key)


def verdict(exercise, judge, rep, best=None, target=None):
    """Same order as the live coach: cheat, then form, then range of motion."""
    v = judge.judge(rep)
    reason, part = judge.cheat.check(rep)
    if reason:
        label, message = "cheat", reason
    elif not v.form_ok:
        label, message, part = "form", f"Check your {v.part}", v.part
    elif target is not None and best is not None and not exercise.reached(best, target):
        label = "incorrect"
        message = "Go a little deeper" if exercise.lower_is_better else "Go a little higher"
    else:
        label, message = "correct", None
    return {"verdict": label, "message": message, "part": part,
            "distance": round(v.distance, 4), "threshold": round(v.threshold, 4),
            "best_angle": None if best is None else round(float(best), 1)}


def judge_rep(exercise_key, rep, reference, target=None, best=None, encoder=None):
    exercise = check_exercise(exercise_key)
    rep = as_reps(rep, "rep")[0]
    ref = as_reps(reference, "reference")
    judge = RepJudge(Reference("api", exercise.key, ref, [0.0] * len(ref)), encoder or get_encoder())
    return verdict(exercise, judge, rep, best, target)


def session_summary(rows, exercise_key, patient, side=None, target=None):
    """
    The judged reps of an uploaded recording as a session summary (same format as the game's,
    cloud/session.py), so it can be saved with POST /sessions. Reference reps are left out.
    """
    from cloud.session import SessionLog
    log = SessionLog(exercise=exercise_key, patient=patient, side=side)
    for r in rows:
        if r["verdict"] == "reference":
            continue
        d, t = r.get("distance"), r.get("threshold")
        confidence = max(0.0, 1.0 - d / (2 * t)) if d is not None and t else 0.0
        log.add_rep(r["verdict"], confidence, best=r.get("best_angle"), distance=d, part=r.get("part"))
    summary = log.summary(goal_angle=target)
    summary["source"] = "upload"
    return summary


def analyze_session(csv_bytes, exercise_key, patient=None, target=None, encoder=None,
                    references_dir=None, side=None):
    """
    Judge every rep of a recorded session. The reference is the patient's saved physio
    reference if there is one, otherwise the first 3 reps labelled correct in the file.
    side ('left' / 'right'): measure a one-sided exercise on that side only.
    With a patient name the result also holds 'summary', ready for POST /sessions.
    """
    exercise = check_exercise(exercise_key)
    if not csv_bytes:
        raise InputError("the file is empty")
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
        f.write(csv_bytes)
        path = Path(f.name)
    try:
        return _analyze_file(path, exercise, patient, target, encoder, references_dir, side)
    finally:
        path.unlink(missing_ok=True)


def insights_for(path, exercise_key, reps, rows, side, threshold):
    """Clinical Insights for the response; a failure there never breaks /analyze."""
    import json
    try:
        from therapy.clinical_insights import clinical_insights
        out = clinical_insights(path, exercise_key, reps, rows, side, threshold)
        json.dumps(out, allow_nan=False)           # must be valid JSON, or the whole response would fail
        return out
    except Exception as err:                       # additive extra: report, do not fail the request
        return {"version": 1, "status": "error", "message": f"{type(err).__name__}: {err}"}


def ghost_for(path, reps, rows, reference_reps, source):
    """3D Ghost Replay for the response; a failure there never breaks /analyze."""
    import json
    try:
        from therapy.ghost_replay import ghost_replay
        out = ghost_replay(reps, reference_reps, rows, source=source, path=path)
        json.dumps(out, allow_nan=False)
        return out
    except Exception as err:                       # additive extra: report, do not fail the request
        return {"version": 1, "status": "error", "message": f"{type(err).__name__}: {err}"}


def _analyze_file(path, exercise, patient, target, encoder, references_dir, side):
    from model.session_reps import session_reps
    try:
        reps, ignored = session_reps(path, exercise.key, side=side, with_ignored=True)
    except (KeyError, ValueError, IndexError) as err:
        raise InputError(f"not a ReMotion recording ({type(err).__name__}: {err})")
    if not reps:
        raise InputError("no reps found in this recording for this exercise")

    saved = load_reference(patient, exercise.key, references_dir) if patient else None
    if saved is not None:
        ref, source, skip = saved.reps, "saved physio reference", set()
    else:
        first = [i for i, r in enumerate(reps) if r.label == "correct"][:REF_REPS]
        if len(first) < REF_REPS:
            raise InputError(f"need {REF_REPS} reps labelled correct to use as the reference "
                             "(or a saved physio reference for this patient)")
        ref, source, skip = np.stack([reps[i].sample for i in first]), "first 3 correct reps", set(first)

    judge = RepJudge(Reference(patient or "upload", exercise.key, ref, [0.0] * len(ref)),
                     encoder or get_encoder())
    rows = []
    for i, r in enumerate(reps):
        row = {"rep": i + 1, "recorded_label": r.label, "start_frame": r.start, "end_frame": r.end}
        if i in skip:
            row.update(verdict="reference", message="used as the reference", part=None,
                       distance=None, threshold=round(judge.threshold, 4), best_angle=round(r.best, 1))
        else:
            row.update(verdict(exercise, judge, r.sample, r.best, target))
        rows.append(row)
    judged = [r for r in rows if r["verdict"] != "reference"]
    counts = {k: sum(r["verdict"] == k for r in judged) for k in ("correct", "incorrect", "form", "cheat")}
    labels = sorted({r["recorded_label"] for r in judged} | {i.label for i in ignored})
    verdicts = ["correct", "incorrect", "form", "cheat", "ignored"]
    crosstab = {lab: {v: sum(r["recorded_label"] == lab and r["verdict"] == v for r in judged) for v in verdicts}
                for lab in labels}
    for i in ignored:
        crosstab[i.label]["ignored"] += 1
    summary = session_summary(rows, exercise.key, patient.strip(), side, target) if patient and patient.strip() else None
    return {"exercise": exercise.key, "reference": source, "reps": rows, "counts": counts, "summary": summary,
            "threshold": round(judge.threshold, 4), "crosstab": crosstab,
            "ignored": [{"recorded_label": i.label, "best_angle": None if i.best is None else round(i.best, 1),
                         "start_frame": i.start, "end_frame": i.end} for i in ignored],
            "plausible_range": sorted([exercise.min_peak, exercise.max_peak]),
            "clinical_insights": insights_for(path, exercise.key, reps, rows, side, judge.threshold),
            "ghost_replay": ghost_for(path, reps, rows, ref,
                                      "physio_reference" if saved is not None else "session_reference_reps")}
