"""
ReMotion - small SVG charts for the dashboard.
Drawn in Python so the dashboard works offline (no chart library to download).
"""
from html import escape

W, H = 460, 230
PAD_L, PAD_R, PAD_T, PAD_B = 44, 16, 14, 40


def _nice_range(values, pad=0.1):
    lo, hi = min(values), max(values)
    if lo == hi:
        lo, hi = lo - 1, hi + 1
    span = hi - lo
    return lo - span * pad, hi + span * pad


def _frame(y_lo, y_hi, labels, y_fmt="{:.0f}"):
    """Axes, 4 horizontal grid lines with values, and short x labels."""
    parts = []
    plot_h = H - PAD_T - PAD_B
    for i in range(5):
        v = y_lo + (y_hi - y_lo) * i / 4
        y = PAD_T + plot_h - plot_h * i / 4
        parts.append(f'<line x1="{PAD_L}" x2="{W - PAD_R}" y1="{y:.1f}" y2="{y:.1f}" stroke="#eceef2"/>')
        parts.append(f'<text x="{PAD_L - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="11" '
                     f'fill="#6b7385">{escape(y_fmt.format(v))}</text>')
    n = len(labels)
    step = max(1, n // 6)
    for i, lab in enumerate(labels):
        if i % step == 0 or i == n - 1:
            x = _x(i, n)
            parts.append(f'<text x="{x:.1f}" y="{H - PAD_B + 16}" text-anchor="middle" font-size="11" '
                         f'fill="#6b7385">{escape(lab)}</text>')
    return parts


def _x(i, n):
    plot_w = W - PAD_L - PAD_R
    return PAD_L + (plot_w * (i + 0.5) / n)


def _y(v, lo, hi):
    plot_h = H - PAD_T - PAD_B
    return PAD_T + plot_h - plot_h * (v - lo) / (hi - lo)


def _svg(parts, title):
    return (f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{escape(title)}" '
            f'font-family="-apple-system, Helvetica, Arial, sans-serif">' + "".join(parts) + "</svg>")


def line_chart(labels, values, color, title, unit=""):
    """Line with dots; missing values (None) leave a gap."""
    known = [v for v in values if v is not None]
    if not known:
        return '<p class="muted">No data yet.</p>'
    lo, hi = _nice_range(known)
    span = hi - lo                                        # avoid repeated axis labels
    decimals = "{:.2f}" if span < 1 else "{:.1f}" if span < 10 else "{:.0f}"
    parts = _frame(lo, hi, labels, decimals + unit)
    n = len(values)
    points = [(_x(i, n), _y(v, lo, hi)) for i, v in enumerate(values) if v is not None]
    if len(points) > 1:
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        parts.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2.5"/>')
    for (x, y), v in zip(points, known):
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}">'
                     f'<title>{v}{unit}</title></circle>')
    return _svg(parts, title)


def stacked_bars(labels, series, title):
    """series = [(name, values, color), ...] stacked on top of each other."""
    totals = [sum(vals[i] for _, vals, _ in series) for i in range(len(labels))]
    if not totals or max(totals) == 0:
        return '<p class="muted">No data yet.</p>'
    hi = max(totals) * 1.1
    parts = _frame(0, hi, labels)
    n = len(labels)
    bar_w = (W - PAD_L - PAD_R) / n * 0.6
    for i in range(n):
        base = 0
        for name, vals, color in series:
            v = vals[i]
            if v:
                y_top, y_bot = _y(base + v, 0, hi), _y(base, 0, hi)
                parts.append(f'<rect x="{_x(i, n) - bar_w / 2:.1f}" y="{y_top:.1f}" width="{bar_w:.1f}" '
                             f'height="{y_bot - y_top:.1f}" fill="{color}"><title>{name}: {v}</title></rect>')
            base += v
    legend_x = PAD_L
    for name, _, color in series:
        parts.append(f'<rect x="{legend_x}" y="{H - 14}" width="10" height="10" fill="{color}"/>'
                     f'<text x="{legend_x + 14}" y="{H - 5}" font-size="11" fill="#1d2433">{escape(name)}</text>')
        legend_x += 24 + 6 * len(name)            # room for the longest label
    return _svg(parts, title)
