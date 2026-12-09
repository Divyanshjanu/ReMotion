"""
ReMotion - Streamlit web app (front end). It only talks to the REST API
(service/api.py), so it can run anywhere: laptop, Docker, cloud.

    streamlit run app/streamlit_app.py
API address: REMOTION_API (default http://localhost:8000).
"""
import os

import pandas as pd
import requests
import streamlit as st

API = os.environ.get("REMOTION_API", "http://localhost:8000").rstrip("/")
TIMEOUT = 60


def api_get(path):
    r = requests.get(f"{API}{path}", timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def error_text(r):
    try:
        return r.json().get("detail", r.text)
    except ValueError:
        return r.text


st.set_page_config(page_title="ReMotion", layout="wide")
st.title("ReMotion")
st.caption("Physiotherapy reps judged against the physio's reference reps. Numbers only, no video.")

try:
    health = api_get("/health")
    exercises = api_get("/exercises")
except requests.RequestException as err:
    st.error(f"Cannot reach the ReMotion API at {API}. Start it with: "
             f"uvicorn service.api:app --port 8000  ({err.__class__.__name__})")
    st.stop()

names = {e["key"]: e["name"] for e in exercises}
with st.sidebar:
    st.subheader("Model")
    st.metric("Distance threshold", health["threshold"])
    st.write(f"Backend: **{health['backend']}**")
    st.write(f"API: `{API}`")

check, progress = st.tabs(["Check a recording", "Patient progress"])

with check:
    st.write("Upload a session recorded with `experiments.record_session`. ReMotion cuts it into reps "
             "like the live game and judges each one: cheat, then form, then range of motion.")
    c1, c2, c3 = st.columns(3)
    exercise = c1.selectbox("Exercise", list(names), format_func=names.get)
    patient = c2.text_input("Patient (uses their saved physio reference if there is one)", "")
    use_target = c3.checkbox("Check a target angle")
    target = c3.number_input("Target angle (deg)", value=100.0, step=5.0) if use_target else None
    upload = st.file_uploader("Session CSV", type=["csv"])

    if upload is not None and st.button("Analyze", type="primary"):
        data = {"exercise": exercise}
        if patient.strip():
            data["patient"] = patient.strip()
        if target is not None:
            data["target"] = str(target)
        with st.spinner("Judging reps..."):
            try:
                r = requests.post(f"{API}/analyze", files={"file": (upload.name, upload.getvalue(), "text/csv")},
                                  data=data, timeout=TIMEOUT)
            except requests.RequestException as err:
                st.error(f"API call failed: {err}")
                st.stop()
        if r.status_code != 200:
            st.error(f"{r.status_code}: {error_text(r)}")
        else:
            out = r.json()
            counts = out["counts"]
            cols = st.columns(5)
            cols[0].metric("Reps judged", sum(counts.values()))
            for col, key in zip(cols[1:], ("correct", "incorrect", "form", "cheat")):
                col.metric(key.capitalize(), counts[key])
            st.write(f"Reference: **{out['reference']}** · threshold {out['threshold']}")
            df = pd.DataFrame(out["reps"])
            st.dataframe(df[["rep", "recorded_label", "verdict", "message", "distance", "best_angle"]],
                         use_container_width=True, hide_index=True)
            st.write("Recorded label (rows) vs ReMotion's verdict (columns). "
                     "'ignored' = movements the rep cutter threw away as not a real rep.")
            st.dataframe(pd.DataFrame(out["crosstab"]).T, use_container_width=True)
            if out["ignored"]:
                lo, hi = out["plausible_range"]
                with st.expander(f"{len(out['ignored'])} movement(s) ignored "
                                 f"(best angle outside {lo:.0f}-{hi:.0f} deg)"):
                    st.dataframe(pd.DataFrame(out["ignored"]), use_container_width=True, hide_index=True)
            judged = df[df["verdict"] != "reference"].set_index("rep")
            if not judged.empty:
                st.write("Distance to the nearest reference rep (above the threshold = form is off)")
                chart = judged[["distance"]].assign(threshold=out["threshold"])
                st.line_chart(chart)

with progress:
    try:
        patients = api_get("/patients")
    except requests.RequestException as err:
        st.error(f"API call failed: {err}")
        patients = []
    if not patients:
        st.info("No saved sessions yet.")
    else:
        who = st.selectbox("Patient", patients)
        sessions = pd.DataFrame(api_get(f"/sessions/{who}"))
        if sessions.empty:
            st.info("No sessions for this patient.")
        else:
            for key, group in sessions.groupby("exercise", sort=False):
                label = group["best_label"].dropna().iloc[-1] if "best_label" in group and group["best_label"].notna().any() else "Best angle"
                st.subheader(names.get(key, key))
                st.write(f"{label} per session")
                st.line_chart(group.set_index("date")[["best_depth"]].rename(columns={"best_depth": label}))
                show = [c for c in ("date", "side", "reps_correct", "reps_incorrect", "reps_form", "reps_cheat",
                                    "best_depth", "avg_symmetry_gap") if c in group]
                st.dataframe(group[show], use_container_width=True, hide_index=True)
