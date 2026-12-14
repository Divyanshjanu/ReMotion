"""
ReMotion - 3D Ghost Replay: every rep replayed as a 3D stick figure next to a "ghost"
of the reference movement, built only from the saved joint coordinates (no video is
recorded or stored anywhere in ReMotion).

What goes in is what POST /analyze already has:
    reps        the reps model/session_reps.py cut (each rep.sample = 30 frames x 102 features:
                3 angles + 33 MediaPipe world landmarks, hip-centred and scaled by shoulder width)
    reference   the reps the judge compared against, same format: the patient's saved physio
                reference (data/references/<patient>/<exercise>.npz) or, without one, the first
                3 reps recorded as correct in the file

Per rep and for the ghost:
    1. keep 13 joints (nose, shoulders, elbows, wrists, hips, knees, ankles)
    2. time-normalise to FRAMES frames (0-100% of the rep) by linear interpolation
    3. put the feet (ankle midpoint) at the origin in every frame, so the body moves over fixed
       feet like it does in the room (hips drop in a squat; the hips are used if the ankles were
       never seen), divide by the rep's median torso length (shoulder midpoint to hip midpoint),
       turn MediaPipe's y-down axes into z-up, turn the body around the vertical axis so the
       hip line at the start of the rep points along +x, and take out the camera's tilt so the
       person stands straight up at the start of the rep
    4. deviation = distance between the patient's joint and the ghost's joint (in torso lengths)

Deviation is a description of how this rep's path differs from the reference path, not a
verdict and not a diagnosis. Nothing here touches the models, the judge, or the live game.
"""
import csv

import numpy as np

FRAMES = 25
JOINTS = {   # name -> MediaPipe landmark index (left/right = the patient's own side)
    "nose": 0,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
}
NAMES = list(JOINTS)
_J = {name: i for i, name in enumerate(NAMES)}
BONES = [(_J[a], _J[b]) for a, b in (
    ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("nose", "left_shoulder"), ("nose", "right_shoulder"))]

ANGLE_FEATURES = 3
HIGH_DEVIATION = 0.25        # torso lengths (~12 cm for a 50 cm torso): joint drawn in red in the replay
MIN_TORSO = 1e-3             # smaller: shoulders and hips were not seen properly
YAW_FRAMES = 3               # the body's facing direction is taken from the first frames of the rep
MAX_TILT_DEG = 40            # camera tilt taken out up to this angle (standing straight at the start)
MAX_REPS = 40                # keeps the response small; the rest are listed as not included
DECIMALS = 2                 # 0.01 torso length is about 5 mm: finer than the camera can measure
CAPTION = "Reconstructed from 3D joint coordinates only — no video recorded or stored."
NOTE = ("Deviation = distance between the patient's joint and the ghost's joint at the same point of "
        "the rep, in torso lengths (shoulder-to-hip distance). It describes the movement, it is not a diagnosis.")
SOURCES = {
    "physio_reference": "mean of the physio's saved reference reps for this patient",
    "session_reference_reps": "mean of the first reps recorded as correct in this file "
                              "(the same reps the judge used; no saved physio reference)",
}


def has_landmarks(path):
    """True if the CSV has the 3D landmark columns of model/recorder.py."""
    with open(path, newline="") as f:
        header = next(csv.reader(f), [])
    return all(f"lm{i}_{k}" in header for i in JOINTS.values() for k in ("x", "y", "z"))


def joints_of(sample):
    """One rep's features [frames, 102] -> 13 joints [frames, 13, 3] (MediaPipe axes). NaN if missing."""
    sample = np.asarray(sample, dtype=float)
    pts = sample[:, ANGLE_FEATURES:].reshape(len(sample), -1, 3)[:, list(JOINTS.values())]
    pts = pts.copy()
    pts[~np.isfinite(pts)] = np.nan
    pts[np.all(pts == 0, axis=-1)] = np.nan          # never seen in the rep: the feature filler left 0
    return pts


def resample_frames(pts, frames=FRAMES):
    """[n, J, 3] -> [frames, J, 3] at equal steps of the rep (0-100%), ignoring missing frames per joint."""
    n = len(pts)
    out = np.full((frames, pts.shape[1], 3), np.nan)
    if n == 0:
        return out
    src = np.linspace(0.0, 1.0, n) if n > 1 else np.zeros(1)
    dst = np.linspace(0.0, 1.0, frames)
    for j in range(pts.shape[1]):
        for k in range(3):
            v = pts[:, j, k]
            ok = np.isfinite(v)
            if ok.sum() >= 2:
                out[:, j, k] = np.interp(dst, src[ok], v[ok])
            elif ok.sum() == 1:
                out[:, j, k] = v[ok][0]
    return out


def anchor(pts, hip):
    """Per frame: the ankle midpoint (the feet stay put); where the ankles are missing, the hips plus the
    rep's usual hip-to-feet offset; if the ankles were never seen, the hips."""
    feet = (pts[:, _J["left_ankle"]] + pts[:, _J["right_ankle"]]) / 2
    seen = np.all(np.isfinite(feet), axis=1)
    if not seen.any():
        return hip
    offset = np.median((feet - hip)[seen & np.all(np.isfinite(hip), axis=1)], axis=0) \
        if (seen & np.all(np.isfinite(hip), axis=1)).any() else np.zeros(3)
    return np.where(seen[:, None], feet, hip + offset)


def normalise(pts):
    """
    Feet at the origin, scaled by the median torso length, z up, facing direction fixed.
    Returns [frames, J, 3] or None if hips / shoulders were never seen.
    """
    hip = (pts[:, _J["left_hip"]] + pts[:, _J["right_hip"]]) / 2
    shoulder = (pts[:, _J["left_shoulder"]] + pts[:, _J["right_shoulder"]]) / 2
    with np.errstate(invalid="ignore"):
        torso = np.linalg.norm(shoulder - hip, axis=1)
    ok = np.isfinite(torso)
    if not ok.any():
        return None
    scale = float(np.median(torso[ok]))
    if not np.isfinite(scale) or scale < MIN_TORSO:
        return None
    centred = (pts - anchor(pts, hip)[:, None, :]) / scale
    # MediaPipe world: x across the image, y down, z away from the camera -> x, depth, up
    xyz = np.stack([centred[..., 0], centred[..., 2], -centred[..., 1]], axis=-1)
    hips = xyz[:YAW_FRAMES, _J["right_hip"]] - xyz[:YAW_FRAMES, _J["left_hip"]]
    hips = hips[np.all(np.isfinite(hips), axis=1)]
    if len(hips):
        d = np.median(hips, axis=0)
        if np.hypot(d[0], d[1]) > 1e-6:
            a = -np.arctan2(d[1], d[0])
            c, s = np.cos(a), np.sin(a)
            x, y = xyz[..., 0].copy(), xyz[..., 1].copy()
            xyz[..., 0], xyz[..., 1] = c * x - s * y, s * x + c * y
    return stand_upright(xyz)


def stand_upright(xyz):
    """
    Take out the camera's tilt: at the start of a rep the person stands straight, so turn the body
    (forward/back, then sideways) until the line from the feet to the shoulders is vertical there.
    The lean during the rep stays. Skipped if that line is more than MAX_TILT_DEG off vertical.
    """
    mid = (xyz[:YAW_FRAMES, _J["left_shoulder"]] + xyz[:YAW_FRAMES, _J["right_shoulder"]]) / 2
    mid = mid[np.all(np.isfinite(mid), axis=1)]
    if not len(mid):
        return xyz
    v = np.median(mid, axis=0)                          # feet are at the origin
    if v[2] <= 0 or np.degrees(np.arctan2(np.hypot(v[0], v[1]), v[2])) > MAX_TILT_DEG:
        return xyz
    out = xyz.copy()
    for a, b in ((1, 2), (0, 2)):                       # forward/back (y-z), then sideways (x-z)
        t = np.arctan2(v[a], v[b])
        c, s = np.cos(t), np.sin(t)
        p, q = out[..., a].copy(), out[..., b].copy()
        out[..., a], out[..., b] = c * p - s * q, s * p + c * q
        v = np.array(v, dtype=float)
        v[a], v[b] = c * v[a] - s * v[b], s * v[a] + c * v[b]
    return out


def skeleton(sample, frames=FRAMES):
    """One rep's features -> normalised, time-normalised skeleton [frames, 13, 3], or None."""
    return normalise(resample_frames(joints_of(sample), frames))


def make_ghost(reference_reps, frames=FRAMES):
    """Joint-wise mean of the reference reps' skeletons (they are time-normalised, so frames line up)."""
    skels = [s for s in (skeleton(r, frames) for r in reference_reps) if s is not None]
    if not skels:
        return None
    stack = np.stack(skels)
    with np.errstate(invalid="ignore"), _quiet():
        return np.nanmean(stack, axis=0)


class _quiet:
    """Silence numpy's 'mean of empty slice' when a joint is missing everywhere."""
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *exc):
        return self._w.__exit__(*exc)


def deviation(patient, ghost):
    """Per frame and joint: distance between patient and ghost (torso lengths), NaN if either is missing."""
    with np.errstate(invalid="ignore"):
        return np.linalg.norm(patient - ghost, axis=-1)


def rep_summary(dev):
    """Mean and peak deviation, where the peak is (0-100% of the rep), and the joint that moved most differently."""
    with _quiet():
        per_frame = np.nanmean(dev, axis=1)
        per_joint = np.nanmean(dev, axis=0)
    if not np.isfinite(per_frame).any():
        return {"mean_deviation": None, "peak_deviation": None, "peak_phase_pct": None,
                "worst_joint": None, "worst_joint_deviation": None, "high_deviation_frames": 0}
    peak = int(np.nanargmax(per_frame))
    worst = int(np.nanargmax(per_joint))
    same = per_frame[peak] < 1e-6                     # identical to the ghost: no peak, no worst joint
    return {"mean_deviation": float(np.nanmean(per_frame)), "peak_deviation": float(per_frame[peak]),
            "peak_phase_pct": None if same else round(100.0 * peak / max(1, len(per_frame) - 1)),
            "worst_joint": None if same else NAMES[worst], "worst_joint_deviation": float(per_joint[worst]),
            # frames in which at least one joint is past HIGH_DEVIATION (drawn red in the replay)
            "high_deviation_frames": int(np.sum(np.nanmax(np.where(np.isfinite(dev), dev, -1), axis=1)
                                                > HIGH_DEVIATION))}


def bounds(skeletons, pad=0.15):
    """One fixed cube around every frame of every skeleton, so the 3D view never rescales while playing."""
    pts = np.concatenate([s.reshape(-1, 3) for s in skeletons])
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if not len(pts):
        return {"x": [-1, 1], "y": [-1, 1], "z": [-1, 1]}
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    centre, half = (lo + hi) / 2, float((hi - lo).max()) / 2 + pad
    return {k: [round(float(centre[i] - half), 2), round(float(centre[i] + half), 2)] for i, k in enumerate("xyz")}


def _round(arr):
    """Array -> nested lists rounded to DECIMALS, NaN -> None."""
    out = np.round(np.asarray(arr, dtype=float), DECIMALS).tolist()

    def fix(v):
        if isinstance(v, list):
            return [fix(x) for x in v]
        return v if np.isfinite(v) else None
    return fix(out)


def json_safe(value):
    """NaN / inf -> None, numpy numbers -> Python (same rule as Clinical Insights)."""
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return round(v, 4) if np.isfinite(v) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def unavailable(reason):
    return {"version": 1, "status": "unavailable", "reason": reason, "caption": CAPTION}


def ghost_replay(reps, reference_reps, rows=None, source="session_reference_reps", path=None,
                 frames=FRAMES, max_reps=MAX_REPS):
    """
    The Ghost Replay block of POST /analyze.
    reps: SessionRep list; reference_reps: [k, 30, 102] (what the judge compared against);
    rows: the /analyze rep rows (verdict, best angle) in the same order as reps; source: a key of SOURCES.
    """
    if path is not None and not has_landmarks(path):
        return unavailable("this recording has no 3D landmark columns (lm0_x ...)")
    if not reps:
        return unavailable("no reps in this recording")
    if reference_reps is None or len(reference_reps) == 0:
        return unavailable("no reference reps to build the ghost from")
    ghost = make_ghost(reference_reps, frames)
    if ghost is None:
        return unavailable("the reference reps have no usable hip and shoulder positions")

    rows = rows or [{} for _ in reps]
    out_reps, skels, skipped = [], [ghost], []
    for i, rep in enumerate(reps):
        row = rows[i] if i < len(rows) else {}
        number = row.get("rep", i + 1)
        if len(out_reps) >= max_reps:
            skipped.append(number)
            continue
        skel = skeleton(rep.sample, frames)
        if skel is None:
            skipped.append(number)
            continue
        dev = deviation(skel, ghost)
        skels.append(skel)
        out_reps.append({
            "rep": number, "recorded_label": row.get("recorded_label", getattr(rep, "label", None)),
            "verdict": row.get("verdict"), "best_angle": row.get("best_angle", round(float(rep.best), 1)),
            **rep_summary(dev),
            "frames": _round(skel)})          # per-joint deviation = |frames - ghost|: the app recomputes it
    if not out_reps:
        return unavailable("no rep had usable hip and shoulder positions")

    judged = [r for r in out_reps if r["mean_deviation"] is not None and r["verdict"] != "reference"]
    most = max(judged or out_reps, key=lambda r: r["mean_deviation"] or -1)
    return json_safe({
        "version": 1, "status": "ok", "caption": CAPTION, "note": NOTE,
        "frames": frames, "units": "torso lengths", "high_deviation": HIGH_DEVIATION,
        "joints": NAMES, "bones": [list(b) for b in BONES],
        "ghost_source": source, "ghost_label": SOURCES.get(source, source),
        "ghost_reps": int(len(reference_reps)), "ghost": _round(ghost),
        "bounds": bounds(skels),
        "reps": out_reps, "reps_total": len(reps), "reps_included": len(out_reps), "reps_skipped": skipped,
        "most_different_rep": most["rep"],
    })
