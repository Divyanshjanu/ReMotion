"""
ReMotion - REST API for the model (FastAPI). The Streamlit app talks to this.

    GET  /health                         model loaded? backend (keras / tflite), threshold
    GET  /exercises                      the exercise library
    POST /judge                          one rep vs reference reps -> verdict
    POST /analyze                        upload a recorded session CSV -> a verdict per rep
    GET  /patients                       patients that have sessions
    GET  /sessions/{patient}             their session summaries
    GET  /references/{patient}/{exercise}   is there a physio reference?
    POST /references/{patient}/{exercise}   save one (3+ reps)

Run from the ReMotion folder:
    uvicorn service.api:app --host 0.0.0.0 --port 8000
    open http://localhost:8000/docs for the interactive API page
Data folders can be moved with REMOTION_DATA (default: data).
"""
import os
import time
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from service import core

app = FastAPI(title="ReMotion API", version="1.0",
              description="Judges physiotherapy exercise reps against a physio's reference reps.")


def data_dir():
    return Path(os.environ.get("REMOTION_DATA", "data"))


def encoder_dep():
    """Dependency so tests can swap in a small fake encoder."""
    try:
        return core.get_encoder()
    except FileNotFoundError as err:
        raise HTTPException(503, f"model not available: {err}")


class JudgeRequest(BaseModel):
    exercise: str = Field(examples=["squat"])
    rep: list = Field(description="30 frames x 102 features")
    reference: list = Field(description="k reference reps, each 30 x 102 (k >= 1)")
    target: float | None = Field(None, description="this level's target angle (range check)")
    best_angle: float | None = Field(None, description="the rep's best angle, for the range check")


class ReferenceRequest(BaseModel):
    reps: list = Field(description="3 or more reps, each 30 x 102")
    peaks: list[float] | None = None
    side: str | None = None


def bad_input(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except core.InputError as err:
        raise HTTPException(400, str(err))


@app.get("/health")
def health(encoder=Depends(encoder_dep)):
    return {"status": "ok", **core.encoder_info(encoder)}


@app.get("/exercises")
def exercises():
    return [{"key": e.key, "name": e.name, "angle": e.angle, "lower_is_better": e.lower_is_better,
             "default_start": e.default_start, "default_goal": e.default_goal, "one_side": e.one_side,
             "best_label": e.best_label or f"Best {e.angle} angle", "short_angle": e.short_angle or e.angle}
            for e in core.EXERCISES.values()]


@app.post("/judge")
def judge(req: JudgeRequest, encoder=Depends(encoder_dep)):
    t0 = time.perf_counter()
    out = bad_input(core.judge_rep, req.exercise, req.rep, req.reference, req.target,
                    req.best_angle, encoder)
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return out


@app.post("/analyze")
async def analyze(file: UploadFile = File(...), exercise: str = Form(...),
                  patient: str | None = Form(None), target: float | None = Form(None),
                  encoder=Depends(encoder_dep)):
    content = await file.read()
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(413, "file too large (max 20 MB)")
    return bad_input(core.analyze_session, content, exercise, patient, target, encoder,
                     data_dir() / "references")


@app.get("/patients")
def patients():
    from cloud.upload import load_local
    names = {s.get("patient") for s in load_local(data_dir() / "sessions") if s.get("patient")}
    return sorted(names, key=str.lower)


@app.get("/sessions/{patient}")
def sessions(patient: str):
    from cloud.upload import load_local
    return load_local(data_dir() / "sessions", patient)


@app.get("/references/{patient}/{exercise}")
def get_reference(patient: str, exercise: str):
    from model.reference import load_reference
    bad_input(core.check_exercise, exercise)
    ref = load_reference(patient, exercise, data_dir() / "references")
    if ref is None:
        raise HTTPException(404, f"no reference for {patient} / {exercise}")
    return {"patient": ref.patient, "exercise": ref.exercise, "reps": len(ref.reps),
            "peaks": ref.peaks, "side": ref.side, "created": ref.created}


@app.post("/references/{patient}/{exercise}", status_code=201)
def save_reference(patient: str, exercise: str, req: ReferenceRequest):
    from model.reference import Reference
    bad_input(core.check_exercise, exercise)
    reps = bad_input(core.as_reps, req.reps, "reps")
    if len(reps) < core.REF_REPS:
        raise HTTPException(400, f"need at least {core.REF_REPS} reference reps, got {len(reps)}")
    peaks = req.peaks if req.peaks and len(req.peaks) == len(reps) else [0.0] * len(reps)
    path = Reference(patient, exercise, reps, peaks, req.side).save(data_dir() / "references")
    return {"saved": str(path), "reps": len(reps)}
