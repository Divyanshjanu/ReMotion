"""
ReMotion - Streamlit web app (front end for the physiotherapist). It only talks to the
REST API (service/api.py), so it can run anywhere: laptop, Docker, cloud.

    streamlit run app/streamlit_app.py
API address: REMOTION_API (default http://localhost:8000).

Tabs:
    Check a recording   upload a session CSV, every rep judged like the live game, plus
                        Clinical insights (fatigue drift, left/right favoring, painful arc) and a
                        3D Ghost Replay of each rep against the reference (joint coordinates only)
    Patient progress    saved session summaries per exercise: best angle, left/right gap, reps
"""
import html
import os

import altair as alt
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

API = os.environ.get("REMOTION_API", "http://localhost:8000").rstrip("/")
API_KEY = os.environ.get("REMOTION_API_KEY")       # only needed when the API requires it
TIMEOUT = 60

# MedTech palette: teal for actions, emerald good, amber warning, coral red only for alerts, slate reference
BRAND = "#0D9488"
BRAND_DARK = "#0F766E"
GOOD, WARN, ALERT, SLATE = "#10B981", "#F59E0B", "#EF4444", "#64748B"
VERDICTS = ["correct", "incorrect", "form", "cheat", "reference"]
VERDICT_COLORS = {"correct": GOOD, "incorrect": WARN, "form": "#F97316",
                  "cheat": ALERT, "reference": SLATE}
VERDICT_NAMES = {"correct": "Good", "incorrect": "Not far enough", "form": "Form off",
                 "cheat": "Cheat", "reference": "Reference"}
SIDE_COLORS = {"left": BRAND, "right": "#0EA5E9", "both": BRAND}

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea { font-family: 'Inter', sans-serif !important; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; height: 0; }
.stApp { background: #F4F7FA; }
.block-container { padding: 2rem 2.5rem 3rem; max-width: 1280px; }
h2, h3 { font-weight: 700 !important; letter-spacing: -0.3px; color: #0f172a; }

/* hero */
.rm-hero { border-radius: 20px; padding: 28px 32px; color: white; margin-bottom: 18px;
           background: radial-gradient(circle at 85% 20%, rgba(255,255,255,.18), transparent 40%),
                       linear-gradient(120deg, #0B1220 0%, #0F3D4C 55%, #0D9488 100%);
           box-shadow: 0 12px 32px rgba(11,18,32,.22); }
.rm-hero h1 { color: white !important; font-size: 40px !important; font-weight: 800 !important; margin: 0 !important;
              padding: 0 !important; letter-spacing: -1px; }
.rm-hero p { margin: 4px 0 14px; opacity: .9; font-size: 15.5px; }
.rm-pills { display: flex; flex-wrap: wrap; gap: 8px; }
.rm-pill { font-size: 12.5px; padding: 5px 12px; border-radius: 999px; background: rgba(255,255,255,.16);
           border: 1px solid rgba(255,255,255,.28); backdrop-filter: blur(4px); }
.rm-pill.ok::before { content: ""; display: inline-block; width: 7px; height: 7px; border-radius: 50%;
                      background: #34D399; margin-right: 7px; box-shadow: 0 0 0 3px rgba(52,211,153,.25); }

/* tabs as a segmented control */
.stTabs [role="tablist"], .stTabs [data-baseweb="tab-list"] { background: white; padding: 5px; border-radius: 14px;
      gap: 4px; box-shadow: 0 1px 2px rgba(15,23,42,.06); width: fit-content; border: none; }
[data-testid="stTab"], button[data-baseweb="tab"] { padding: 8px 18px !important; border-radius: 10px; }
[data-testid="stTab"][aria-selected="true"], button[data-baseweb="tab"][aria-selected="true"] { background: #CCFBF1; }
[data-testid="stTab"][aria-selected="true"] p, button[data-baseweb="tab"][aria-selected="true"] p { color: #0F766E; font-weight: 600; }
.stTabs .react-aria-SelectionIndicator, div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] { display: none; }

/* cards */
[data-testid="stVerticalBlockBorderWrapper"]:has(.rm-card-mark),
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .rm-card-mark) {
      background: #FFFFFF; border: 1px solid #E2E8F0 !important; border-radius: 16px; padding: 22px 24px;
      box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px rgba(15,23,42,.05); }
[data-testid="stElementContainer"]:has(.rm-card-mark), .element-container:has(.rm-card-mark) { display: none; }
div[data-testid="stMetric"] { background: #f8fafc; border-radius: 14px; padding: 14px 18px; }
[data-testid="stMetricValue"] { font-weight: 700; }
.stButton button[kind="primary"] { background: #0D9488; border: none; color: #FFFFFF;
      border-radius: 10px; padding: .55rem 1.8rem; font-weight: 600; box-shadow: 0 6px 16px rgba(13,148,136,.28); }
.stButton button[kind="primary"]:hover { background: #0F766E; color: #FFFFFF; }
[data-testid="stFileUploaderDropzone"] { border-radius: 14px; border: 1.5px dashed #99D5CF; background: #F8FBFB; }

/* KPI cards */
.rm-cards { display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px; margin: 6px 0 14px; }
.rm-card { background: #FFFFFF; border-radius: 16px; padding: 16px 18px; border: 1px solid #E2E8F0;
           box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px rgba(15,23,42,.05); }
.rm-card .l { font-size: 13px; color: #64748b; display: flex; align-items: center; gap: 8px; }
.rm-card .l i { width: 9px; height: 9px; border-radius: 50%; background: var(--c); box-shadow: 0 0 0 4px var(--t); }
.rm-card .n { font-size: 34px; font-weight: 800; letter-spacing: -1px; margin-top: 6px; color: #0f172a; }
.rm-card .s { font-size: 12px; color: #94a3b8; }
.rm-bar { display: flex; height: 10px; border-radius: 999px; overflow: hidden; margin: 0 0 6px; background: #e2e8f0; }
.rm-bar span { display: block; height: 100%; }

/* rep timeline */
.rm-strip { display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 10px; }
.rm-rep { width: 38px; height: 38px; border-radius: 12px; color: white; font-size: 13px; font-weight: 700;
          display: flex; align-items: center; justify-content: center; box-shadow: 0 4px 10px rgba(15,23,42,.12); }
.rm-legend { font-size: 12.5px; color: #64748b; display: flex; gap: 16px; flex-wrap: wrap; }
.rm-legend i { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px; }
.rm-meta { font-size: 13px; color: #64748b; margin-bottom: 8px; }

/* sidebar */
[data-testid="stSidebar"] { background: #0B1220; }
[data-testid="stSidebar"] * { color: #e2e8f0; }
[data-testid="stSidebar"] [data-testid="stMetric"] { background: rgba(255,255,255,.06); }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.12); }
[data-testid="stSidebar"] code { background: rgba(255,255,255,.08); color: #99F6E4 !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] { border: 1px solid rgba(255,255,255,.12); border-radius: 12px; }
.rm-logo { font-size: 22px; font-weight: 800; letter-spacing: -.5px; }
.rm-logo span { background: linear-gradient(135deg, #5EEAD4, #0D9488); -webkit-background-clip: text;
                -webkit-text-fill-color: transparent; }
.rm-step { display: flex; gap: 10px; margin: 10px 0; font-size: 13.5px; line-height: 1.45; }
.rm-step b { flex: none; width: 24px; height: 24px; border-radius: 8px; background: rgba(45,212,191,.18);
             color: #5EEAD4 !important; display: flex; align-items: center; justify-content: center; font-size: 12px; }
.rm-empty { text-align: center; padding: 48px 20px; background: #FFFFFF; border-radius: 16px; color: #64748b;
            border: 1px solid #E2E8F0;
            box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 10px 30px rgba(15,23,42,.06); }
</style>
"""


def card():
    """A white rounded card (a bordered container with a hidden marker the CSS looks for)."""
    box = st.container(border=True)
    box.markdown('<span class="rm-card-mark"></span>', unsafe_allow_html=True)
    return box


def chart_style(chart):
    """Same quiet look for every Altair chart."""
    return chart.configure(font="Inter", background="#ffffff", padding=8).configure_view(strokeWidth=0).configure_axis(
        gridColor="#eef0f5", domain=False, tickColor="#eef0f5", labelColor="#64748b", titleColor="#64748b",
        labelFontSize=11.5, titleFontSize=12, titleFontWeight=500).configure_legend(
        labelColor="#475569", labelFontSize=12, symbolSize=90)


FLAG_STYLE = {   # flag -> (colour, short word on the card)
    "stable": (GOOD, "Stable"), "symmetric": (GOOD, "Symmetric"), "none": (GOOD, "Smooth"),
    "mild": (WARN, "Mild drift"), "significant": (ALERT, "Significant drift"),
    "favoring": (ALERT, "Favoring"), "painful_arc": (ALERT, "Painful arc?"),
    "not_applicable": (SLATE, "N/A"), "insufficient_reps": (SLATE, "Too few reps"),
    "insufficient_data": (SLATE, "Not enough data"), "error": (SLATE, "Unavailable"),
}


def insight_cards(ins):
    """Three cards: fatigue, asymmetry, painful arc, each coloured by its flag."""
    cells = []
    for key, title in (("fatigue", "Fatigue drift"), ("asymmetry", "Left / right"), ("painful_arc", "Painful arc")):
        part = ins.get(key) or {}
        color, word = FLAG_STYLE.get(part.get("flag"), (SLATE, "–"))
        cells.append(f'<div style="flex:1;min-width:180px;background:white;border-radius:16px;padding:14px 16px;'
                     f'border-left:6px solid {color};box-shadow:0 1px 2px rgba(15,23,42,.05)">'
                     f'<div style="font-size:12.5px;color:#64748b">{title}</div>'
                     f'<div style="font-size:20px;font-weight:700;color:{color}">{html.escape(word)}</div>'
                     f'<div style="font-size:12.5px;color:#334155;margin-top:4px">{html.escape(part.get("summary", ""))}</div></div>')
    return f'<div style="display:flex;gap:12px;flex-wrap:wrap;margin:4px 0 8px">{"".join(cells)}</div>'


def fatigue_chart(fatigue):
    """Range lost per rep vs the first reps (positive = less range), with the mild / significant lines."""
    df = pd.DataFrame(fatigue.get("series") or [])
    if df.empty or df["rom_loss_deg"].isna().all():
        return None
    line = alt.Chart(df).mark_line(point=True, color=BRAND, strokeWidth=3).encode(
        x=alt.X("rep:Q", title="Rep", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("rom_loss_deg:Q", title="Range lost vs first reps (deg)"),
        tooltip=["rep", alt.Tooltip("best_angle:Q", format=".1f"), alt.Tooltip("rom_loss_deg:Q", format=".1f"),
                 alt.Tooltip("distance:Q", format=".3f")])
    lines = pd.DataFrame({"y": [8, 15], "what": ["mild", "significant"]})
    rules = alt.Chart(lines).mark_rule(strokeDash=[6, 4]).encode(
        y="y:Q", color=alt.Color("what:N", scale=alt.Scale(domain=["mild", "significant"], range=[WARN, ALERT]),
                                 legend=alt.Legend(orient="top", title=None)))
    return chart_style((line + rules).properties(height=240))


def asymmetry_chart(asym):
    """L/R gap (symmetry index at the peak) per rep, coloured by the side that moved less."""
    df = pd.DataFrame(asym.get("series") or [])
    if df.empty:
        return None
    df["Side moving less"] = df["less_range_side"].fillna("equal").str.capitalize()
    bars = alt.Chart(df).mark_bar(cornerRadius=4).encode(
        x=alt.X("rep:O", title="Rep"), y=alt.Y("si_peak_pct:Q", title="L/R gap at peak (%)"),
        color=alt.Color("Side moving less:N", scale=alt.Scale(domain=["Left", "Right", "Equal"],
                                                              range=[SIDE_COLORS["left"], SIDE_COLORS["right"], SLATE]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["rep", "best_left", "best_right", "si_peak_pct", "si_mean_pct", "Side moving less"])
    rule = alt.Chart(pd.DataFrame({"t": [asym.get("threshold_pct", 15)]})).mark_rule(
        color=ALERT, strokeDash=[6, 4]).encode(y="t:Q")
    return chart_style((bars + rule).properties(height=240))


def arc_chart(arc):
    """Speed in each angle band relative to the rep's typical speed (1 = normal); flagged bands in red."""
    df = pd.DataFrame(arc.get("profile") or [])
    if df.empty:
        return None
    df["Band"] = df["band"]
    df["State"] = df["flagged"].map({True: "Hesitation", False: "Normal"})
    bars = alt.Chart(df).mark_bar(cornerRadius=4).encode(
        x=alt.X("Band:N", sort=alt.SortField("band_start"), title="Angle band", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("median_speed_ratio:Q", title="Speed vs typical (1 = normal)"),
        color=alt.Color("State:N", scale=alt.Scale(domain=["Normal", "Hesitation"], range=[BRAND, ALERT]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Band", "reps", "median_speed_ratio", "hesitant_fraction"])
    rule = alt.Chart(pd.DataFrame({"t": [0.5]})).mark_rule(color=WARN, strokeDash=[6, 4]).encode(y="t:Q")
    return chart_style((bars + rule).properties(height=240))


def show_insights(ins):
    """The Clinical Insights section under an analysis (needs the API's clinical_insights field)."""
    with card():
        st.subheader("Clinical insights")
        if ins.get("status") == "error":
            st.caption(f"Could not compute insights for this file: {ins.get('message')}")
            return
        n = len(ins.get("reps_used", []))
        basis = (ins.get("basis") or "all reps").split(" (")[0]          # drop internal notes in brackets
        based = f"Based on {n} {basis}." if basis != "all reps" else f"Based on all {n} reps."
        st.caption(f"{ins.get('disclaimer', '')} {based}")
        st.markdown(insight_cards(ins), unsafe_allow_html=True)
        fat, asym, arc = st.columns(3)
        for col, title, chart, note in (
                (fat, "Fatigue drift", fatigue_chart(ins.get("fatigue", {})),
                 "Dashed lines: 8 deg (mild) and 15 deg (significant) less range than the first reps."),
                (asym, "Left / right per rep", asymmetry_chart(ins.get("asymmetry", {})),
                 "Dashed line: 15% gap, about double a healthy squat in our tests."),
                (arc, "Speed through the movement", arc_chart(ins.get("painful_arc", {})),
                 "Under the dashed line: the movement slowed to less than half its usual speed.")):
            col.markdown(f"**{title}**")
            if chart is None:
                col.caption("Nothing to plot for this recording.")
            else:
                col.altair_chart(chart, use_container_width=True, theme=None)
                col.caption(note)


GHOST_COLOR, PATIENT_COLOR, HOT_COLOR = "#86efac", "#0891b2", "#EF4444"


def _arr(nested):
    """JSON lists (None for missing) -> float array with NaN."""
    import numpy as np
    return np.array(nested, dtype=float)


def joint_deviation(rep, ghost):
    """Per frame and joint: distance between the patient's joint and the ghost's (torso lengths)."""
    import numpy as np
    with np.errstate(invalid="ignore"):
        return np.linalg.norm(_arr(rep["frames"]) - _arr(ghost), axis=-1)


def _bone_xyz(frame, bones):
    """One frame's joints -> x, y, z lists for all bones, with gaps between bones."""
    xs, ys, zs = [], [], []
    for a, b in bones:
        for j in (a, b):
            p = frame[j]
            xs.append(p[0])
            ys.append(p[1])
            zs.append(p[2])
        xs.append(None)
        ys.append(None)
        zs.append(None)
    return xs, ys, zs


def view_box(*skeletons, pad=0.25):
    """A fixed cube around the ghost and this rep (all frames), so the view does not rescale while it plays."""
    import numpy as np
    pts = np.concatenate([s.reshape(-1, 3) for s in skeletons])
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if not len(pts):
        return {"x": [-1, 1], "y": [-1, 1], "z": [0, 2]}
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    centre, half = (lo + hi) / 2, float((hi - lo).max()) / 2 + pad
    box = {k: [float(centre[i] - half), float(centre[i] + half)] for i, k in enumerate("xyz")}
    box["z"] = [min(box["z"][0], -0.05), box["z"][1]]        # keep the floor (feet at z = 0) in view
    return box


def start_frame(rep, n):
    """The frame the replay opens on: where the rep differs most from the ghost (else mid-rep), not standing."""
    pct = rep.get("peak_phase_pct")
    if pct is None or n < 2:
        return n // 2
    return int(round(min(100, max(0, pct)) / 100 * (n - 1)))


def ghost_figure(gr, rep):
    """Plotly 3D figure: ghost (green, dashed, see-through) + patient (cyan, red joints where far off),
    animated over the rep with Play / Pause and a 0-100% slider. Axes are fixed for every frame."""
    import numpy as np
    import plotly.graph_objects as go
    ghost, frames, bones = _arr(gr["ghost"]), _arr(rep["frames"]), gr["bones"]
    dev = joint_deviation(rep, gr["ghost"])
    hot = gr.get("high_deviation", 0.25)
    names = [n.replace("_", " ") for n in gr["joints"]]
    pct = np.linspace(0, 100, len(frames)).round().astype(int)

    def nan_to_none(v):
        return [None if not np.isfinite(x) else float(x) for x in v]

    def traces(f):
        gx, gy, gz = _bone_xyz(ghost[f].tolist(), bones)
        px, py, pz = _bone_xyz(frames[f].tolist(), bones)
        d = dev[f]
        colors = [HOT_COLOR if np.isfinite(x) and x > hot else PATIENT_COLOR for x in d]
        text = [f"{n}: {x:.2f}" if np.isfinite(x) else f"{n}: -" for n, x in zip(names, d)]
        return [
            go.Scatter3d(x=gx, y=gy, z=gz, mode="lines", name="Ghost (reference)", opacity=0.7,
                         line=dict(color=GHOST_COLOR, width=16), hoverinfo="skip"),
            go.Scatter3d(x=nan_to_none(ghost[f, :, 0]), y=nan_to_none(ghost[f, :, 1]), z=nan_to_none(ghost[f, :, 2]),
                         mode="markers", showlegend=False, opacity=0.7, marker=dict(size=7, color=GHOST_COLOR),
                         hoverinfo="skip"),
            go.Scatter3d(x=px, y=py, z=pz, mode="lines", name=f"Rep {rep['rep']}",
                         line=dict(color=PATIENT_COLOR, width=6), hoverinfo="skip"),
            go.Scatter3d(x=nan_to_none(frames[f, :, 0]), y=nan_to_none(frames[f, :, 1]),
                         z=nan_to_none(frames[f, :, 2]), mode="markers", name="Joints", showlegend=False,
                         marker=dict(size=6, color=colors, line=dict(width=0)), text=text,
                         hovertemplate="%{text}<extra></extra>"),
        ]

    b = view_box(ghost, frames)
    fig = go.Figure(data=traces(start_frame(rep, len(frames))),
                    frames=[go.Frame(data=traces(f), name=str(p)) for f, p in enumerate(pct)])
    # legend only: the joints' own colours vary per frame, so the legend dot is drawn here in red
    fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers", name="Joint far from ghost",
                               marker=dict(size=6, color=HOT_COLOR), hoverinfo="skip"))
    step = {"frame": {"duration": 120, "redraw": True}, "transition": {"duration": 0}, "mode": "immediate"}
    fig.update_layout(
        height=560, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="#ffffff", font=dict(family="Inter"),
        legend=dict(orientation="h", y=1.02, x=0),
        scene=dict(xaxis=dict(range=b["x"], title="", showticklabels=False, autorange=False),
                   yaxis=dict(range=b["y"], title="", showticklabels=False, autorange=False),
                   zaxis=dict(range=b["z"], title="", showticklabels=False, autorange=False),
                   aspectmode="cube", camera=dict(eye=dict(x=0.55, y=-1.25, z=0.3), up=dict(x=0, y=0, z=1),
                                                  center=dict(x=0, y=0, z=-0.05))),
        updatemenus=[dict(type="buttons", direction="left", x=0, y=-0.02, xanchor="left", yanchor="top",
                          showactive=False, buttons=[
                              dict(label="▶ Play", method="animate", args=[None, {**step, "fromcurrent": True}]),
                              dict(label="❚❚ Pause", method="animate",
                                   args=[[None], {**step, "frame": {"duration": 0, "redraw": False}}])])],
        sliders=[dict(active=0, x=0.18, y=-0.02, len=0.8, xanchor="left", yanchor="top",
                      currentvalue=dict(prefix="Rep phase: ", suffix="%"),
                      steps=[dict(label=str(p), method="animate", args=[[str(p)], step]) for p in pct],
                      font=dict(size=10))])
    return fig


PLAYER_JS = """
function start() {
const g = document.getElementById("g"), ph = document.getElementById("ph"), lab = document.getElementById("lab");
Plotly.newPlot(g, FIG.data, FIG.layout, {displaylogo: false, responsive: true});
let at = START, timer = null;
function camera() {            // the view the person has turned to right now
  const s = g._fullLayout && g._fullLayout.scene && g._fullLayout.scene._scene;
  return s && s.getCamera ? s.getCamera() : null;
}
function show(k) {             // next frame, drawn with that same view (never back to the start view)
  at = k;
  const f = FRAMES[k], cam = camera();
  Plotly.update(g, {x: f.x, y: f.y, z: f.z, "marker.color": [GC, GC, PC, f.c], text: [null, null, null, f.t]},
                cam ? {"scene.camera": cam} : {}, [0, 1, 2, 3]);
  ph.value = k;
  lab.textContent = "Rep phase: " + PCT[k] + "%";
}
function pause() { if (timer) { clearInterval(timer); timer = null; } }
document.getElementById("play").onclick = () => {
  if (timer) return;
  if (at >= FRAMES.length - 1) show(0);
  timer = setInterval(() => { if (at >= FRAMES.length - 1) { pause(); return; } show(at + 1); }, STEP_MS);
};
document.getElementById("pause").onclick = pause;
ph.oninput = () => { pause(); show(+ph.value); };
}
(function wait() { if (window.Plotly) start(); else setTimeout(wait, 50); })();   // CDN or the backup copy
"""


def ghost_player_html(gr, rep, plotly_js=None):
    """The 3D replay as a small page with its own Play / Pause / slider. Plotly's built-in Play redraws
    the scene every frame and puts the camera back to the start view; this player reads the camera
    the person turned to before every frame and keeps it."""
    import json
    import plotly
    fig = ghost_figure(gr, rep)
    frames = [{"x": [t.x for t in f.data], "y": [t.y for t in f.data], "z": [t.z for t in f.data],
               "c": list(f.data[3].marker.color), "t": list(f.data[3].text)} for f in fig.frames]
    pct = [int(f.name) for f in fig.frames]
    start = start_frame(rep, len(frames))
    fig.frames = ()
    fig.layout.updatemenus = ()                        # this page has its own Play / Pause / slider
    fig.layout.sliders = ()
    fig.update_layout(height=540, template="plotly_white", font=dict(family="Inter, Arial, sans-serif"))
    if plotly_js is None:
        v = _plotly_js_version()
        backup = f"https://cdn.jsdelivr.net/npm/plotly.js-dist-min@{v}/plotly.min.js"
        plotly_js = (f'<script src="https://cdn.plot.ly/plotly-{v}.min.js" onerror="var s=document.createElement('
                     f"'script');s.src='{backup}';document.head.appendChild(s)\"></script>")
    data = json.dumps(fig.to_plotly_json(), cls=plotly.utils.PlotlyJSONEncoder)
    btn = ("font:600 14px Inter,Arial,sans-serif;padding:8px 14px;border:1px solid #CBD5E1;border-radius:8px;"
           "background:#FFFFFF;color:#0F172A;cursor:pointer")
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">{plotly_js}</head>
<body style="margin:0;background:#FFFFFF">
<div id="g" style="height:540px"></div>
<div style="display:flex;gap:12px;align-items:center;font:14px Inter,Arial,sans-serif;color:#334155;padding:4px 4px 0">
<button id="play" style="{btn}">&#9654; Play</button><button id="pause" style="{btn}">&#10074;&#10074; Pause</button>
<input id="ph" type="range" min="0" max="{len(frames) - 1}" value="{start}" style="flex:1;accent-color:{PATIENT_COLOR}">
<span id="lab" style="min-width:130px">Rep phase: {pct[start]}%</span></div>
<script>
const FIG = {data};
const FRAMES = {json.dumps(frames)};
const PCT = {json.dumps(pct)}, GC = "{GHOST_COLOR}", PC = "{PATIENT_COLOR}", STEP_MS = 120, START = {start};
{PLAYER_JS}
</script></body></html>"""


def _plotly_js_version():
    """plotly.js version bundled with the installed plotly package (for the matching CDN file)."""
    from plotly.offline import get_plotlyjs_version
    return get_plotlyjs_version()


def ghost_label(rep):
    dev = rep.get("mean_deviation")
    angle = rep.get("best_angle")
    return (f"Rep {rep['rep']} · {VERDICT_NAMES.get(rep.get('verdict'), rep.get('verdict') or '-')}"
            + (f" · {angle:.0f}°" if angle is not None else "")
            + (f" · deviation {dev:.2f}" if dev is not None else ""))


def ghost_strip(gr, rep):
    """Small summary: ghost source, joint that moved most differently, verdict."""
    worst = (rep.get("worst_joint") or "none").replace("_", " ")
    phase = rep.get("peak_phase_pct")
    verdict = rep.get("verdict") or "-"
    color = VERDICT_COLORS.get(verdict, SLATE)
    cells = [("Ghost", gr.get("ghost_label", gr.get("ghost_source", ""))),
             ("Most different joint", worst + (f" (at {phase}% of the rep)" if phase is not None else "")),
             ("Mean / peak deviation", f"{rep.get('mean_deviation') or 0:.2f} / {rep.get('peak_deviation') or 0:.2f} "
                                       "torso lengths"),
             ("Verdict", f'<b style="color:{color}">{html.escape(VERDICT_NAMES.get(verdict, verdict))}</b>')]
    body = "".join(f'<div style="flex:1;min-width:160px"><div style="font-size:12px;color:#64748b">{k}</div>'
                   f'<div style="font-size:13.5px;color:#0f172a">{v if k == "Verdict" else html.escape(str(v))}</div></div>'
                   for k, v in cells)
    return f'<div style="display:flex;gap:16px;flex-wrap:wrap;margin:2px 0 6px">{body}</div>'


def show_ghost(gr):
    """The 3D Ghost Replay section under Clinical insights (needs the API's ghost_replay field)."""
    with card():
        st.subheader("3D Ghost Replay (Privacy-First)")
        st.caption(gr.get("caption") or "Reconstructed from 3D joint coordinates only — no video recorded or stored.")
        if gr.get("status") != "ok":
            st.caption(f"Replay not available for this file: {gr.get('reason') or gr.get('message')}")
            return
        reps = gr.get("reps") or []
        numbers = [r["rep"] for r in reps]
        start = numbers.index(gr["most_different_rep"]) if gr.get("most_different_rep") in numbers else 0
        chosen = st.selectbox("Rep", numbers, index=start,
                              format_func=lambda n: ghost_label(reps[numbers.index(n)]))
        rep = reps[numbers.index(chosen)]
        st.markdown(ghost_strip(gr, rep), unsafe_allow_html=True)
        try:
            page = ghost_player_html(gr, rep)
        except ImportError:
            st.caption("The 3D view needs the plotly package (pip install plotly).")
            return
        components.html(page, height=600)
        st.caption(f"Wide light green = ghost; thin cyan = this rep; red joints = more than {gr.get('high_deviation', 0.25)} "
                   f"torso lengths from the ghost. {gr.get('note', '')}")


def api_get(path):
    r = requests.get(f"{API}{path}", timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def error_text(r):
    try:
        return r.json().get("detail", r.text)
    except ValueError:
        return r.text


def legend(keys):
    items = "".join(f'<span><i style="background:{VERDICT_COLORS[k]}"></i>{VERDICT_NAMES[k]}</span>' for k in keys)
    return f'<div class="rm-legend">{items}</div>'


def count_cards(counts):
    """Total + one card per verdict (with its share of the judged reps), and a bar of the shares."""
    total = sum(counts.values())

    def card(label, n, color, sub):
        return (f'<div class="rm-card" style="--c:{color};--t:{color}22"><div class="l"><i></i>{label}</div>'
                f'<div class="n">{n}</div><div class="s">{sub}</div></div>')
    cards = [card("Reps judged", total, BRAND, "after the reference reps")]
    cards += [card(VERDICT_NAMES[k], counts.get(k, 0), VERDICT_COLORS[k],
                   f"{100 * counts.get(k, 0) / total:.0f}% of judged" if total else "–")
              for k in ("correct", "incorrect", "form", "cheat")]
    bar = "".join(f'<span style="width:{100 * counts.get(k, 0) / total:.2f}%;background:{VERDICT_COLORS[k]}"></span>'
                  for k in ("correct", "incorrect", "form", "cheat") if total and counts.get(k))
    return f'<div class="rm-cards">{"".join(cards)}</div><div class="rm-bar">{bar}</div>'


def rep_strip(reps):
    """One coloured square per rep, in order; hover shows the coach message."""
    chips = []
    for r in reps:
        tip = html.escape(f"Rep {r['rep']}: {VERDICT_NAMES.get(r['verdict'], r['verdict'])}"
                          + (f" - {r['message']}" if r.get("message") else ""))
        chips.append(f'<div class="rm-rep" title="{tip}" style="background:{VERDICT_COLORS.get(r["verdict"], "#999")}">'
                     f'{r["rep"]}</div>')
    return f'<div class="rm-strip">{"".join(chips)}</div>'


def color_verdict(value):
    color = VERDICT_COLORS.get(value)
    return f"color: white; background-color: {color}; font-weight: 600" if color else ""


def rep_table(reps):
    """Rep-by-rep table with the verdict column coloured."""
    df = pd.DataFrame(reps)[["rep", "recorded_label", "verdict", "message", "distance", "best_angle"]]
    df = df.rename(columns={"rep": "Rep", "recorded_label": "Recorded as", "verdict": "Verdict",
                            "message": "Coach message", "distance": "Distance", "best_angle": "Best angle (deg)"})
    df["Coach message"] = df["Coach message"].fillna("")
    # written as text so empty values show as blanks, not "None"
    df["Distance"] = [("" if pd.isna(v) else f"{v:.3f}") for v in pd.to_numeric(df["Distance"], errors="coerce")]
    df["Best angle (deg)"] = [("" if pd.isna(v) else f"{v:.1f}") for v in pd.to_numeric(df["Best angle (deg)"], errors="coerce")]
    return df.style.map(color_verdict, subset=["Verdict"])


def distance_chart(reps, threshold):
    """Each judged rep as a dot coloured by its verdict, the threshold as a dashed line."""
    df = pd.DataFrame(reps)
    df = df[df["verdict"] != "reference"].dropna(subset=["distance"])
    if df.empty:
        return None
    df["Verdict"] = df["verdict"].map(VERDICT_NAMES)
    scale = alt.Scale(domain=[VERDICT_NAMES[k] for k in VERDICTS], range=[VERDICT_COLORS[k] for k in VERDICTS])
    base = alt.Chart(df).encode(x=alt.X("rep:Q", title="Rep", axis=alt.Axis(tickMinStep=1)))
    line = base.mark_line(color="#cbd5e1", strokeWidth=2, interpolate="monotone").encode(y="distance:Q")
    dots = base.mark_circle(size=150, opacity=1, stroke="white", strokeWidth=2).encode(
        y=alt.Y("distance:Q", title="Distance"),
        color=alt.Color("Verdict:N", scale=scale, legend=alt.Legend(orient="top", title=None)),
        tooltip=["rep", "Verdict", alt.Tooltip("distance:Q", format=".3f"), "message", "best_angle"])
    rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(color=ALERT, strokeDash=[6, 4], strokeWidth=1.5).encode(y="t:Q")
    label = alt.Chart(pd.DataFrame({"t": [threshold], "text": [f"threshold {threshold}"]})).mark_text(
        align="left", dx=6, dy=-8, color=ALERT, fontSize=12, fontWeight=600).encode(y="t:Q", text="text:N", x=alt.value(0))
    return chart_style((line + dots + rule + label).properties(height=300))


def symmetry_index(left, right):
    """Same formula as vision/angles.py: |L - R| / max(L, R) x 100."""
    larger = max(abs(left), abs(right))
    return 0.0 if larger == 0 else abs(left - right) / larger * 100.0


def side_gap(group):
    """Latest left session vs latest right session (one-sided exercises), or None."""
    best = {}
    for _, s in group.iterrows():
        if s.get("side") in ("left", "right") and pd.notna(s.get("best_depth")):
            best[s["side"]] = float(s["best_depth"])
    if "left" not in best or "right" not in best:
        return None
    return best["left"], best["right"], symmetry_index(best["left"], best["right"])


def last_value(group, column):
    if column not in group or group[column].dropna().empty:
        return None
    return group[column].dropna().iloc[-1]


SESSION_COLUMNS = {"date": "Date", "side": "Side", "reps_correct": "Good", "reps_incorrect": "Not far enough",
                   "reps_form": "Form off", "reps_cheat": "Cheat", "best_depth": "Best angle (deg)",
                   "avg_symmetry_gap": "L/R gap (%)", "level": "Level"}


def session_table(group):
    """All sessions as text, so missing values show as '–' and angles as 57.3, not None / 57.300000."""
    df = group[[c for c in SESSION_COLUMNS if c in group]].copy()
    for col in df:
        if col in ("best_depth", "avg_symmetry_gap"):
            df[col] = ["–" if pd.isna(v) else f"{v:.1f}" for v in pd.to_numeric(df[col], errors="coerce")]
        elif col.startswith("reps_") or col == "level":
            df[col] = ["–" if pd.isna(v) else str(int(v)) for v in pd.to_numeric(df[col], errors="coerce")]
        else:
            df[col] = ["–" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).capitalize()
                       if col == "side" else str(v) for v in df[col]]
    return df.rename(columns=SESSION_COLUMNS)


def progress_charts(group, label, lower_is_better=False):
    """Best angle per session (one colour per side) and reps per session (stacked by verdict)."""
    df = group.copy()
    df["Session"] = [f"{i + 1} · {str(d)[5:10]}" for i, d in enumerate(df["date"])]
    df["Side"] = df.get("side", pd.Series(["both"] * len(df))).fillna("both").str.capitalize()
    order = list(df["Session"])
    sides = sorted(df["Side"].unique())
    best = alt.Chart(df.dropna(subset=["best_depth"])).mark_line(point=alt.OverlayMarkDef(size=110, filled=True, stroke="white", strokeWidth=2), strokeWidth=3, interpolate="monotone").encode(
        x=alt.X("Session:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("best_depth:Q", title=f"{label} (deg)", scale=alt.Scale(zero=False, reverse=lower_is_better),
                axis=alt.Axis(format=".0f", labelExpr="datum.label + '°'")),
        color=alt.Color("Side:N", scale=alt.Scale(domain=sides, range=[SIDE_COLORS.get(s.lower(), BRAND) for s in sides]),
                        legend=alt.Legend(orient="top", title=None) if len(sides) > 1 else None),
        tooltip=["Session", "Side", alt.Tooltip("best_depth:Q", title=label, format=".1f")]).properties(height=260)
    rows = []
    for _, s in df.iterrows():
        for k in ("correct", "incorrect", "form", "cheat"):
            rows.append({"Session": s["Session"], "Verdict": VERDICT_NAMES[k],
                         "Reps": int(s.get(f"reps_{k}") or 0) if pd.notna(s.get(f"reps_{k}")) else 0})
    keys = ["correct", "incorrect", "form", "cheat"]
    reps = alt.Chart(pd.DataFrame(rows)).mark_bar(cornerRadius=4, width={"band": 0.6}).encode(
        x=alt.X("Session:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Reps:Q", title="Reps"),
        color=alt.Color("Verdict:N", scale=alt.Scale(domain=[VERDICT_NAMES[k] for k in keys],
                                                     range=[VERDICT_COLORS[k] for k in keys]),
                        legend=alt.Legend(orient="top", title=None)),
        order=alt.Order("Verdict:N"),
        tooltip=["Session", "Verdict", "Reps"]).properties(height=260)
    return chart_style(best), chart_style(reps)


st.set_page_config(page_title="ReMotion", page_icon="🏃", layout="wide")
st.markdown(STYLE, unsafe_allow_html=True)

try:
    health = api_get("/health")
    exercises = api_get("/exercises")
except requests.RequestException as err:
    st.title("ReMotion")
    st.error(f"Cannot reach the ReMotion API at {API}. Start it with: "
             f"uvicorn service.api:app --port 8000  ({err.__class__.__name__})")
    st.stop()

st.markdown('<div class="rm-hero"><h1>ReMotion</h1>'
            "<p>Privacy-first edge AI for home physiotherapy: every rep judged against the physio's own reference.</p>"
            '<div class="rm-pills"><span class="rm-pill ok">Live</span>'
            '<span class="rm-pill">Physio-calibrated judging</span>'
            '<span class="rm-pill">Clinical insights</span>'
            '<span class="rm-pill">3D Ghost Replay</span>'
            '<span class="rm-pill">Zero video stored</span></div></div>', unsafe_allow_html=True)

names = {e["key"]: e["name"] for e in exercises}
info = {e["key"]: e for e in exercises}
with st.sidebar:
    st.markdown('<div class="rm-logo">🏃 <span>ReMotion</span></div>', unsafe_allow_html=True)
    st.caption("Physio-prescribed exercises at home, checked rep by rep.")
    st.divider()
    st.subheader("How a rep is judged")
    st.markdown('<div class="rm-step"><b>1</b><div><strong>Cheat</strong>: trunk lean or shoulder twist beyond '
                "what the reference showed</div></div>"
                '<div class="rm-step"><b>2</b><div><strong>Form</strong>: distance to the nearest physio reference '
                "rep above the threshold</div></div>"
                '<div class="rm-step"><b>3</b><div><strong>Range</strong>: best angle did not reach the target</div></div>',
                unsafe_allow_html=True)
    st.divider()
    with st.expander("System & Model Info", expanded=False):
        st.metric("Distance threshold", health["threshold"])
        st.write(f"Backend: **{health['backend']}**")
        st.caption("Contrastive 1D-CNN rep encoder")
        st.caption(f"API: `{API}`")

check, progress = st.tabs(["Check a recording", "Patient progress"])

def reference_hint(patient, exercise):
    """One line under the Patient box: whether this patient has a saved physio reference for the exercise."""
    if not patient.strip():
        return "Tip: enter a patient with a saved physio reference for calibrated form judging."
    try:
        r = requests.get(f"{API}/references/{patient.strip()}/{exercise}", timeout=5)
    except requests.RequestException:
        return "Tip: a patient with a saved physio reference gets calibrated form judging."
    if r.status_code == 200:
        return f"✓ Saved physio reference found ({r.json().get('reps', 3)} reps): reps are judged against it."
    if r.status_code == 404:
        return "No saved physio reference for this patient: reps are judged against the file's first 3 correct reps."
    return "Tip: a patient with a saved physio reference gets calibrated form judging."


def save_summary(summary):
    """POST /sessions; returns (ok, message)."""
    headers = {"X-API-Key": API_KEY} if API_KEY else {}
    try:
        r = requests.post(f"{API}/sessions", json=summary, headers=headers, timeout=TIMEOUT)
    except requests.RequestException as err:
        return False, f"API call failed: {err}"
    if r.status_code != 201:
        return False, f"{r.status_code}: {error_text(r)}"
    return True, f"Saved to Patient progress ({r.json().get('storage')})"


with check:
    one_sided = {e["key"]: e.get("one_side", False) for e in exercises}
    with card():
        st.markdown("**Upload a ReMotion session CSV** to analyze rep quality, clinical biomarkers, "
                    "and 3D movement alignment.")
        c1, c2, c3 = st.columns(3)
        exercise = c1.selectbox("Exercise", list(names), format_func=names.get)
        side = c1.selectbox("Side", ["left", "right"]) if one_sided.get(exercise) else None
        patient = c2.text_input("Patient", "", placeholder="needed to save; uses their physio reference")
        c2.caption(reference_hint(patient, exercise))
        use_target = c3.checkbox("Check a target angle")
        target = c3.number_input("Target angle (deg)", value=100.0, step=5.0) if use_target else None
        upload = st.file_uploader("Session CSV", type=["csv"])
        go = st.button("Analyze", type="primary", disabled=upload is None)

    if upload is not None and go:
        data = {"exercise": exercise}
        if patient.strip():
            data["patient"] = patient.strip()
        if target is not None:
            data["target"] = str(target)
        if side:
            data["side"] = side
        with st.spinner("Judging reps..."):
            try:
                r = requests.post(f"{API}/analyze", files={"file": (upload.name, upload.getvalue(), "text/csv")},
                                  data=data, timeout=TIMEOUT)
            except requests.RequestException as err:
                st.error(f"API call failed: {err}")
                st.stop()
        if r.status_code != 200:
            st.session_state.pop("analysis", None)
            st.error(f"{r.status_code}: {error_text(r)}")
        else:
            # kept across reruns, so the Save button below still has the result after its click
            st.session_state["analysis"] = {"out": r.json(), "exercise": exercise, "target": target,
                                            "file": upload.name, "saved": False}

    shown = st.session_state.get("analysis")
    if shown is not None:
        out, shown_exercise, shown_target = shown["out"], shown["exercise"], shown["target"]
        st.markdown(count_cards(out["counts"]), unsafe_allow_html=True)
        st.markdown(f'<div class="rm-meta">{html.escape(names.get(shown_exercise, shown_exercise))} · '
                    f"{html.escape(shown['file'])} · reference: {html.escape(out['reference'])} · "
                    f"distance threshold {out['threshold']}"
                    + (f" · target {shown_target:.0f}°" if shown_target is not None else "") + "</div>",
                    unsafe_allow_html=True)

        summary = out.get("summary")
        if summary is None:
            st.caption("Type a patient name above and analyze again to save this session to Patient progress.")
        elif shown["saved"]:
            st.success(f"Saved for {summary['patient']}: see the Patient progress tab.")
        elif st.button("Save session to Patient progress"):
            ok, message = save_summary(summary)
            if ok:
                shown["saved"] = True
                st.success(f"{message} for {summary['patient']}.")
            else:
                st.error(message)

        with card():
            st.subheader("Rep timeline")
            st.markdown(rep_strip(out["reps"]) + legend(VERDICTS), unsafe_allow_html=True)

        chart = distance_chart(out["reps"], out["threshold"])
        if chart is not None:
            with card():
                st.subheader("Distance to the nearest reference rep")
                st.caption("Above the dashed line = the rep's form is off. Hover a dot for the coach message.")
                st.altair_chart(chart, use_container_width=True, theme=None)

        if out.get("clinical_insights"):
            show_insights(out["clinical_insights"])
        if out.get("ghost_replay"):
            show_ghost(out["ghost_replay"])

        table, crosstab, ignored = st.tabs(["Rep table", "Recorded label vs verdict",
                                            f"Ignored movements ({len(out['ignored'])})"])
        with table:
            st.dataframe(rep_table(out["reps"]), hide_index=True)
        with crosstab:
            st.caption("Rows: the label given while recording. Columns: ReMotion's verdict. "
                       "'ignored' = movements the rep cutter threw away as not a real rep.")
            st.dataframe(pd.DataFrame(out["crosstab"]).T)
        with ignored:
            if out["ignored"]:
                lo, hi = out["plausible_range"]
                st.caption(f"Best angle outside the plausible {lo:.0f}-{hi:.0f} deg range for this exercise.")
                st.dataframe(pd.DataFrame(out["ignored"]), hide_index=True)
            else:
                st.caption("No movements were ignored.")

with progress:
    try:
        patients = api_get("/patients")
    except requests.RequestException as err:
        st.error(f"API call failed: {err}")
        patients = []
    if not patients:
        st.markdown('<div class="rm-empty"><b>No saved sessions on this server yet.</b><br>'
                    "Sessions arrive from the game (<code>python -m experiments.play --api-url ...</code>) "
                    "or from <i>Save session to Patient progress</i> in the Check a recording tab.</div>",
                    unsafe_allow_html=True)
    else:
        who = st.selectbox("Patient", patients)
        sessions = pd.DataFrame(api_get(f"/sessions/{who}"))
        if sessions.empty:
            st.info("No sessions for this patient.")
        else:
            for key, group in sessions.groupby("exercise", sort=False):
                group = group.reset_index(drop=True)
                # older session files may lack the labels: fall back to the exercise's own words
                label = last_value(group, "best_label") or info.get(key, {}).get("best_label") or "Best angle"
                joint = last_value(group, "symmetry_joint") or info.get(key, {}).get("short_angle") or "joint"
                one_sided = group.get("side", pd.Series(dtype=object)).isin(["left", "right"]).any()
                with card():
                    st.subheader(names.get(key, key))
                    tiles = st.columns(4)
                    tiles[0].metric("Sessions", len(group))
                    best = last_value(group, "best_depth")
                    tiles[1].metric(f"{label} (last)", "–" if best is None else f"{best:.0f}°")
                    good = int(group["reps_correct"].fillna(0).iloc[-1]) if "reps_correct" in group else 0
                    total = int(sum(group[f"reps_{k}"].fillna(0).iloc[-1] for k in ("correct", "incorrect", "form", "cheat")
                                    if f"reps_{k}" in group))
                    tiles[2].metric("Good reps (last session)", f"{good} / {total}")
                    if one_sided:
                        sides = side_gap(group)
                        tiles[3].metric(f"L/R {joint} gap", "–" if sides is None else f"{sides[2]:.1f}%",
                                        help="Latest left session vs latest right session" if sides is None
                                        else f"Latest left {sides[0]:.0f}° vs latest right {sides[1]:.0f}°")
                    else:
                        gap = last_value(group, "avg_symmetry_gap")
                        tiles[3].metric(f"L/R {joint} gap (last session)",
                                        "–" if gap is None else f"{gap:.1f}%")
                    lower = bool(info.get(key, {}).get("lower_is_better"))
                    best_chart, reps_chart = progress_charts(group, label, lower)
                    a, b = st.columns(2)
                    a.caption(f"{label} per session" + (" · lower angle = deeper bend (shown higher)" if lower else ""))
                    if len(group) < 2:
                        a.info("1 session recorded — add another session to view the progression curve.")
                    else:
                        a.altair_chart(best_chart, use_container_width=True, theme=None)
                    b.caption("Reps per session")
                    b.altair_chart(reps_chart, use_container_width=True, theme=None)
                    with st.expander("All sessions"):
                        st.dataframe(session_table(group), hide_index=True)
