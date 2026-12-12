"""
ReMotion - Clinical Insights (phase 1): three screening flags for the physiotherapist,
computed from a recorded session (the same CSV that POST /analyze judges).

    fatigue_drift   does range of motion or form get steadily worse during the session?
    lr_asymmetry    does one side move less than the other, rep after rep? (bilateral only)
    painful_arc     does the movement slow down / hesitate in the same angle band every rep?

These are SCREENING FLAGS from camera angles, not a diagnosis. Thresholds are tied to
what we measured ourselves (docs/evaluation.md): angle error of the camera is about
6-7 deg on average with 95% limits of about +-15 deg, and a healthy person shows an L/R
gap of about 7% in a squat (MediaPipe world 3D, facing the camera).

Nothing here touches the models, the thresholds of the judge, or the live game: the
input is the recorded frames plus the reps that model/session_reps.py already cut.
"""
import csv
from pathlib import Path

import numpy as np

from model.dataset import load_session
from model.session_reps import frame_points
from therapy.exercises import get_exercise
from vision.angles import symmetry_index
from vision.exercise_angles import exercise_angle

MIN_REPS = 4                    # fewer reps: no trend can be told from noise

# Fatigue drift
ROM_MILD_DEG = 8.0              # late reps lose this much range vs the first reps (camera MAE is ~6 deg)
ROM_SIGNIFICANT_DEG = 15.0      # about the camera's 95% limit: clearly beyond measurement noise
DIST_MILD_FRAC = 0.3            # form distance up by this fraction of the judge's threshold
DIST_SIGNIFICANT_FRAC = 0.6

# Asymmetry: symmetry index SI = |L - R| / max(L, R) x 100 (vision/angles.py, same as the
# dashboard's "L/R gap"). Healthy squat in our 2D-vs-3D test: about 7%, so 15% is about double.
ASYMMETRY_FLAG_PCT = 15.0
SAME_SIDE_FRACTION = 0.7        # "consistent" = the same side moves less in at least 70% of flagged reps

# Painful arc
BAND_DEG = 15                   # angle bands, e.g. 60-75, 75-90 deg
INTERIOR = (0.15, 0.85)         # only the middle of the movement: speed is naturally ~0 at rest and at the peak
HESITATION_RATIO = 0.5          # band speed below half the rep's typical speed = hesitation
ARC_MIN_FRACTION = 0.5          # ... in at least half of the reps that pass through the band
ARC_MIN_REPS = 3
MIN_SPAN_DEG = 20               # reps smaller than this are too small to look for an arc
NOMINAL_FPS = 30.0              # used only when a file has no usable timestamps

DISCLAIMER = "Screening flags from camera joint angles, not a diagnosis. Review with the patient."


# ---------------------------------------------------------------- frame data

def read_times(path):
    """time_s of every frame (seconds). Falls back to frame / 30 if the column is missing or flat."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    try:
        t = np.array([float(r["time_s"]) for r in rows], dtype=float)
    except (KeyError, TypeError, ValueError):
        t = None
    if t is None or len(t) < 2 or not np.all(np.diff(t) >= 0) or t[-1] - t[0] <= 0:
        return np.arange(len(rows), dtype=float) / NOMINAL_FPS
    return t


def frame_series(path, exercise, side=None):
    """
    Per frame: time (s), the exercise angle (as the rep cutter sees it), and the left and right
    angle of the exercise's joint (NaN where not visible). Uses the same features and angle
    functions as model/session_reps.py, so frame indices match the reps' start / end.
    """
    features, _ = load_session(path)
    times = read_times(path)[:len(features)]
    angle, left, right = (np.full(len(features), np.nan) for _ in range(3))
    for i, feats in enumerate(features):
        pts = frame_points(feats)
        for arr, s in ((angle, side), (left, "left"), (right, "right")):
            v = exercise_angle(exercise, pts, s)
            if v is not None:
                arr[i] = v
    return times, angle, left, right


def _better(exercise, values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    return float(v.min() if exercise.lower_is_better else v.max())


# ---------------------------------------------------------------- 1. fatigue drift

def fatigue_drift(best_angles, distances, lower_is_better, threshold=None, rep_numbers=None):
    """
    Trend of range of motion (best angle per rep, in the exercise's direction) and of the form
    distance across the session, against the first 2-3 reps. Positive "loss" / "increase" = worse.
    """
    best = np.array([np.nan if b is None else b for b in best_angles], dtype=float)
    dist = np.array([np.nan if d is None else d for d in (distances or [None] * len(best))], dtype=float)
    reps = list(rep_numbers) if rep_numbers is not None else list(range(1, len(best) + 1))
    n = int(np.isfinite(best).sum())
    if n < MIN_REPS:
        return {"status": "insufficient_reps", "flag": "insufficient_reps", "reps": n,
                "summary": f"Not enough reps for a trend (need {MIN_REPS}, got {n})", "series": []}
    k = 3 if n >= 6 else 2
    ok = np.isfinite(best)
    base_rom = float(np.mean(best[ok][:k]))
    loss = (best - base_rom) if lower_is_better else (base_rom - best)
    idx = np.arange(len(best), dtype=float)
    rom_slope = float(np.polyfit(idx[ok], loss[ok], 1)[0])
    rom_late = float(np.mean(loss[ok][-k:]))

    dok = np.isfinite(dist)
    dist_inc = np.full(len(best), np.nan)
    dist_slope = dist_late = base_dist = None
    if dok.sum() >= MIN_REPS:
        base_dist = float(np.mean(dist[dok][:k]))
        dist_inc = dist - base_dist
        dist_slope = float(np.polyfit(idx[dok], dist_inc[dok], 1)[0])
        dist_late = float(np.mean(dist_inc[dok][-k:]))
    thr = float(threshold) if threshold else None

    def level(late, slope, mild, significant):
        if late is None or slope is None or slope <= 0 or mild is None:
            return 0
        return 2 if late >= significant else 1 if late >= mild else 0

    rom_level = level(rom_late, rom_slope, ROM_MILD_DEG, ROM_SIGNIFICANT_DEG)
    dist_level = level(dist_late, dist_slope, None if thr is None else DIST_MILD_FRAC * thr,
                       None if thr is None else DIST_SIGNIFICANT_FRAC * thr)
    severity = max(rom_level, dist_level)

    degraded = (np.nan_to_num(loss, nan=-np.inf) >= ROM_MILD_DEG)
    if thr is not None:
        degraded |= np.nan_to_num(dist_inc, nan=-np.inf) >= DIST_MILD_FRAC * thr
    start = None
    if severity:
        for i in range(k, len(best)):
            if degraded[i] and degraded[i:].mean() >= 0.6:
                start = i
                break
        if start is None:
            hits = [i for i in range(k, len(best)) if degraded[i]]
            start = hits[0] if hits else None
    start_rep = None if start is None else reps[start]
    flag = ["stable", "mild", "significant"][severity]
    if flag == "stable":
        summary = "Stable"
    elif flag == "mild":
        summary = f"Mild fatigue drift after rep {start_rep}" if start_rep else "Mild fatigue drift"
    else:
        summary = (f"Significant fatigue drift after rep {start_rep} — suggest rest" if start_rep
                   else "Significant fatigue drift — suggest rest")
    drivers = [name for name, lv in (("range of motion", rom_level), ("form distance", dist_level)) if lv]
    rnd = lambda v, d=2: None if v is None or not np.isfinite(v) else round(float(v), d)
    return {
        "status": "ok", "flag": flag, "summary": summary, "drift_start_rep": start_rep, "drivers": drivers,
        "reps": n, "baseline_reps": k,
        "rom": {"baseline_best_angle": rnd(base_rom, 1), "slope_deg_per_rep": rnd(rom_slope),
                "late_loss_deg": rnd(rom_late, 1)},
        "distance": {"baseline": rnd(base_dist, 3), "slope_per_rep": rnd(dist_slope, 4),
                     "late_increase": rnd(dist_late, 3), "judge_threshold": rnd(thr, 4)},
        "series": [{"rep": reps[i], "best_angle": rnd(best[i], 1), "rom_loss_deg": rnd(loss[i], 1),
                    "distance": rnd(dist[i], 3)} for i in range(len(best))],
    }


# ---------------------------------------------------------------- 2. L/R asymmetry

def lr_asymmetry(exercise, rep_frames, rep_numbers=None):
    """
    rep_frames: list of (left angles, right angles) arrays, one pair per rep.
    Per rep: SI at the peak (best left vs best right) and the mean SI over the rep's frames,
    plus which side moved less (the side being spared / offloaded).
    """
    reps = list(rep_numbers) if rep_numbers is not None else list(range(1, len(rep_frames) + 1))
    series, both_moved = [], 0
    for num, (left, right) in zip(reps, rep_frames):
        bl, br = _better(exercise, left), _better(exercise, right)
        if bl is None or br is None:
            continue
        moved = exercise.in_rep(bl) and exercise.in_rep(br)
        both_moved += moved
        l, r = np.asarray(left, float), np.asarray(right, float)
        frame_si = [symmetry_index(a, b) for a, b in zip(l, r) if np.isfinite(a) and np.isfinite(b)]
        # less range: knee bent less (larger angle) for knees, arm/leg raised less for raises
        less = ("left" if bl > br else "right") if exercise.lower_is_better else ("left" if bl < br else "right")
        series.append({"rep": num, "best_left": round(bl, 1), "best_right": round(br, 1),
                       "si_peak_pct": round(symmetry_index(bl, br), 1),
                       "si_mean_pct": round(float(np.mean(frame_si)), 1) if frame_si else None,
                       "less_range_side": less if bl != br else None, "both_sides_moved": bool(moved)})
    unilateral = exercise.one_side and both_moved < max(1, len(series)) / 2
    if unilateral:
        return {"status": "not_applicable", "flag": "not_applicable", "summary": "N/A — unilateral exercise",
                "threshold_pct": ASYMMETRY_FLAG_PCT, "series": []}
    if len(series) < MIN_REPS:
        return {"status": "insufficient_reps", "flag": "insufficient_reps", "threshold_pct": ASYMMETRY_FLAG_PCT,
                "summary": f"Not enough reps with both sides visible (need {MIN_REPS}, got {len(series)})",
                "series": series}
    si = np.array([s["si_peak_pct"] for s in series])
    median, above = float(np.median(si)), float(np.mean(si >= ASYMMETRY_FLAG_PCT))
    flagged = [s for s in series if s["si_peak_pct"] >= ASYMMETRY_FLAG_PCT and s["less_range_side"]]
    side, consistent = None, False
    if flagged:
        lefts = sum(s["less_range_side"] == "left" for s in flagged)
        side = "left" if lefts >= len(flagged) - lefts else "right"
        consistent = max(lefts, len(flagged) - lefts) / len(flagged) >= SAME_SIDE_FRACTION
    favoring = (median >= ASYMMETRY_FLAG_PCT or above >= 0.5) and consistent
    if favoring:
        summary = (f"Consistent favoring: {side} side moves less (median L/R gap {median:.0f}%, "
                   f"{above * 100:.0f}% of reps over {ASYMMETRY_FLAG_PCT:.0f}%)")
    else:
        summary = f"Symmetric (median L/R gap {median:.0f}%)"
    return {"status": "ok", "flag": "favoring" if favoring else "symmetric", "summary": summary,
            "less_range_side": side if favoring else None, "median_si_pct": round(median, 1),
            "fraction_reps_over": round(above, 2), "threshold_pct": ASYMMETRY_FLAG_PCT, "series": series}


# ---------------------------------------------------------------- 3. painful arc

def _smooth(values, window):
    if window <= 1 or len(values) < window:
        return values
    pad = window // 2
    padded = np.pad(values, pad, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def _fill(values):
    v = np.asarray(values, dtype=float).copy()
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return None
    v[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), v[ok])
    return v


def clean_times(times):
    """
    Strictly increasing times. Frames written in the same clock tick share a timestamp, and a
    time step of 0 would make the speed infinite: such steps get the typical step instead.
    If most steps are unusable, fall back to a steady NOMINAL_FPS.
    """
    t = np.asarray(times, dtype=float)
    if len(t) < 2:
        return t
    steps = np.diff(t)
    good = np.isfinite(steps) & (steps > 0)
    if good.mean() < 0.5:
        return t[0] + np.arange(len(t)) / NOMINAL_FPS if np.isfinite(t[0]) else np.arange(len(t)) / NOMINAL_FPS
    steps = np.where(good, steps, np.median(steps[good]))
    return np.concatenate([[t[0]], t[0] + np.cumsum(steps)])


def json_safe(value):
    """NaN / infinity -> None everywhere (they are not valid JSON), numpy numbers -> Python."""
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def rep_speed_profile(times, angles):
    """
    One rep -> (band start angle -> mean speed / typical speed) over the middle of the movement,
    plus the typical speed (deg/s). None if the rep is too short or too small.
    """
    t = clean_times(times)
    a = _fill(angles)
    if a is None or len(a) < 6 or len(t) != len(a) or t[-1] - t[0] <= 0:
        return None
    dt = np.median(np.diff(t))
    fps = 1.0 / dt if dt > 0 else NOMINAL_FPS
    window = max(3, int(round(0.15 * fps)) | 1)            # ~0.15 s moving average, odd length
    a = _smooth(a, window)
    speed = np.abs(np.gradient(a, t))
    if not np.all(np.isfinite(speed)):
        return None
    start, far = a[0], a[np.argmax(np.abs(a - a[0]))]
    span = abs(far - start)
    if span < MIN_SPAN_DEG:
        return None
    progress = np.abs(a - start) / span
    inner = (progress >= INTERIOR[0]) & (progress <= INTERIOR[1])
    if inner.sum() < 4:
        return None
    means = {}
    for band in np.unique(np.floor(a[inner] / BAND_DEG) * BAND_DEG):
        sel = inner & (np.floor(a / BAND_DEG) * BAND_DEG == band)
        if sel.sum() >= 2:                                   # need 2+ frames to say anything about a band
            means[int(band)] = float(np.mean(speed[sel]))
    if len(means) < 2:
        return None
    # Typical speed = median over BANDS, not over frames: a long dwell in one band adds many slow
    # frames, and a per-frame median would then call the dwell speed "typical" and hide it.
    typical = float(np.median(list(means.values())))
    if typical <= 0:
        return None
    return {"typical_speed": typical, "bands": {b: m / typical for b, m in means.items()}, "fps": fps}


def painful_arc(rep_traces, rep_numbers=None):
    """
    rep_traces: list of (times, angles) for each rep. A band is flagged when the movement slows to
    under half its typical speed there in at least half of the reps that pass through it.
    """
    reps = list(rep_numbers) if rep_numbers is not None else list(range(1, len(rep_traces) + 1))
    profiles = [(num, rep_speed_profile(t, a)) for num, (t, a) in zip(reps, rep_traces)]
    profiles = [(num, p) for num, p in profiles if p is not None]
    if len(profiles) < ARC_MIN_REPS:
        return {"status": "insufficient_data", "flag": "insufficient_data",
                "summary": f"Not enough usable reps for a speed profile (need {ARC_MIN_REPS}, got {len(profiles)}); "
                           "low frame rates (about 6 fps on the Pi) give too few frames per angle band",
                "band_deg": BAND_DEG, "profile": []}
    stats = {}
    for num, p in profiles:
        for band, ratio in p["bands"].items():
            s = stats.setdefault(band, {"ratios": [], "hesitant_reps": []})
            s["ratios"].append(ratio)
            if ratio < HESITATION_RATIO:
                s["hesitant_reps"].append(num)
    profile = []
    for band in sorted(stats):
        s = stats[band]
        n = len(s["ratios"])
        frac = len(s["hesitant_reps"]) / n
        profile.append({"band": f"{band}–{band + BAND_DEG}°", "band_start": band, "reps": n,
                        "median_speed_ratio": round(float(np.median(s["ratios"])), 2),
                        "hesitant_fraction": round(frac, 2), "hesitant_reps": s["hesitant_reps"],
                        "flagged": n >= ARC_MIN_REPS and frac >= ARC_MIN_FRACTION})
    flagged = [p for p in profile if p["flagged"]]
    if not flagged:
        return {"status": "ok", "flag": "none", "summary": "No consistent painful arc detected",
                "band_deg": BAND_DEG, "reps_used": len(profiles), "profile": profile}
    lo = min(p["band_start"] for p in flagged)
    hi = max(p["band_start"] for p in flagged) + BAND_DEG
    frac = max(p["hesitant_fraction"] for p in flagged)
    ratio = min(p["median_speed_ratio"] for p in flagged)
    confidence = "high" if frac >= 0.75 else "medium"
    severity = "strong" if ratio < 0.3 else "moderate"
    return {"status": "ok", "flag": "painful_arc", "band_deg": BAND_DEG, "reps_used": len(profiles),
            "range": f"{lo}°–{hi}°", "range_deg": [lo, hi], "confidence": confidence, "severity": severity,
            "summary": f"Possible painful arc at {lo}°–{hi}° (hesitation in {frac * 100:.0f}% of reps, "
                       f"speed down to {ratio * 100:.0f}% of normal)",
            "profile": profile}


# ---------------------------------------------------------------- whole session

def pick_reps(recorded_labels):
    """
    Which reps to analyse. In our acted test recordings the person does half reps and cheat reps
    on purpose (labels recorded while filming); those would look like "drift" or "favoring".
    So when such labels are present, only the reps recorded as correct are used.
    """
    labels = list(recorded_labels)
    if any(l in ("incorrect", "cheat") for l in labels):
        return [i for i, l in enumerate(labels) if l == "correct"], "reps recorded as correct (acted test recording)"
    return list(range(len(labels))), "all reps"


def clinical_insights(path, exercise_key, reps, rows=None, side=None, threshold=None):
    """
    path: the recording (CSV). reps: SessionRep list from model/session_reps.py.
    rows: the judged rows from service/core.analyze_session (for the form distance), optional.
    """
    exercise = get_exercise(exercise_key)
    times, angle, left, right = frame_series(Path(path), exercise, side)
    chosen, basis = pick_reps([r.label for r in reps])
    numbers = [i + 1 for i in chosen]
    distances = [rows[i].get("distance") if rows else None for i in chosen]
    pick_side = side if side in ("left", "right") else None
    traces, lr = [], []
    for i in chosen:
        r = reps[i]
        sl = slice(r.start, r.end)
        lr.append((left[sl], right[sl]))
        trace = angle[sl]
        if pick_side is None and exercise.one_side:          # arm/leg raise: the side that moved more
            spans = [np.nanmax(np.abs(x - x[np.isfinite(x)][0])) if np.isfinite(x).sum() > 1 else -1
                     for x in (left[sl], right[sl])]
            trace = left[sl] if spans[0] >= spans[1] else right[sl]
        traces.append((times[sl], trace))
    return json_safe({
        "version": 1, "basis": basis, "reps_used": numbers, "disclaimer": DISCLAIMER,
        "fatigue": fatigue_drift([reps[i].best for i in chosen], distances, exercise.lower_is_better,
                                 threshold, numbers),
        "asymmetry": lr_asymmetry(exercise, lr, numbers),
        "painful_arc": painful_arc(traces, numbers),
    })
