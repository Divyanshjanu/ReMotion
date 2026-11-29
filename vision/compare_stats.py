"""
ReMotion - statistics that compare 2D, 3D and smoothed 3D knee angles.

Each row is one frame with keys like 'l2', 'r2' (2D left/right knee),
'l3', 'r3' (3D) and 'l3s', 'r3s' (3D smoothed). None = not measured.
"""
import numpy as np

from vision.angles import symmetry_index

SQUAT_ANGLE = 150        # frames where a knee is below this count as "in a squat"
IMPOSSIBLE_ANGLE = 40    # a front-facing squat should not read below this


def _vals(rows, key):
    return [r[key] for r in rows]


DEFAULT_METHODS = (("2D", "l2", "r2"), ("3D depth", "l3", "r3"),
                   ("3D depth sm.", "l3s", "r3s"), ("MP world 3D", "lw", "rw"))


def summarize(rows, methods=DEFAULT_METHODS):
    """Return {method: {stat: value}} for the frames in 'rows'."""
    out = {}
    for name, lk, rk in methods:
        if rows and lk not in rows[0]:
            continue                      # this method was not recorded
        left, right = _vals(rows, lk), _vals(rows, rk)
        both = [(l, r) for l, r in zip(left, right) if l is not None and r is not None]
        squat = [(l, r) for l, r in both if min(l, r) < SQUAT_ANGLE]
        known = [v for v in left + right if v is not None]

        # Frame-to-frame jumps: real movement is the same for every method,
        # so a method with bigger jumps is adding noise.
        jumps = [abs(b - a) for seq in (left, right)
                 for a, b in zip(seq, seq[1:]) if a is not None and b is not None]

        out[name] = {
            "frames_measured": len(both),
            "missing_pct": 100 * (1 - len(both) / max(1, len(rows))),
            "squat_frames": len(squat),
            "avg_gap_in_squat_pct": float(np.mean([symmetry_index(l, r) for l, r in squat])) if squat else None,
            "impossible_pct": 100 * sum(v < IMPOSSIBLE_ANGLE for v in known) / max(1, len(known)),
            "avg_jump_deg": float(np.mean(jumps)) if jumps else None,
            "deepest_deg": float(np.percentile([min(l, r) for l, r in both], 5)) if both else None,
        }
    return out


def format_table(summary):
    """Pretty text table for the terminal (and for the report)."""
    labels = [("frames_measured", "Frames measured", "{:.0f}"),
              ("missing_pct", "Missing (%)", "{:.1f}"),
              ("squat_frames", "Frames in squat", "{:.0f}"),
              ("avg_gap_in_squat_pct", "Avg L/R gap in squat (%)", "{:.1f}"),
              ("impossible_pct", "Impossible angles (%)", "{:.1f}"),
              ("avg_jump_deg", "Avg frame-to-frame jump (deg)", "{:.2f}"),
              ("deepest_deg", "Deepest knee, 5th pct (deg)", "{:.1f}")]
    names = list(summary)
    lines = [f"{'':32s}" + "".join(f"{n:>14s}" for n in names)]
    for key, label, fmt in labels:
        cells = []
        for n in names:
            v = summary[n][key]
            cells.append(f"{(fmt.format(v) if v is not None else '--'):>14s}")
        lines.append(f"{label:32s}" + "".join(cells))
    return "\n".join(lines)
