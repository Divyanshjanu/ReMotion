"""
ReMotion - REST API for the model (FastAPI). The Streamlit app talks to this.

    GET  /health                         model loaded? backend (keras / tflite), threshold
    GET  /exercises                      the exercise library
    POST /judge                          one rep vs reference reps -> verdict
    POST /analyze                        upload a recorded session CSV -> a verdict per rep
    GET  /patients                       patients that have sessions
    GET  /sessions/{patient}             their session summaries
    POST /sessions                       save one session summary (from the Pi game or the web app)
    GET  /references/{patient}/{exercise}   is there a physio reference?
    POST /references/{patient}/{exercise}   save one (3+ reps)

Run from the ReMotion folder:
    uvicorn service.api:app --host 0.0.0.0 --port 8000
    open http://localhost:8000/docs for the interactive API page
Data folders can be moved with REMOTION_DATA (default: data).
Sessions go to Azure Blob Storage when AZURE_STORAGE_CONNECTION_STRING is set
(container REMOTION_STORAGE_CONTAINER, default "sessions"); see cloud/storage.py.
If REMOTION_API_KEY is set, POST /sessions needs the header X-API-Key with that value.
"""
import os
import time
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field, field_validator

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


class SessionSummary(BaseModel):
    """A session summary as written by cloud/session.py SessionLog.summary(); extra keys are kept."""
    model_config = ConfigDict(extra="allow")
    patient: str = Field(min_length=1, max_length=100, examples=["ana"])
    exercise: str = Field(examples=["squat"])
    date: str = Field(min_length=10, max_length=25, examples=["2026-12-09 10:30"])
    reps_total: int = Field(ge=0, le=10000)
    reps_correct: int = Field(ge=0, le=10000)
    reps_incorrect: int = Field(0, ge=0, le=10000)
    reps_form: int = Field(0, ge=0, le=10000)
    reps_cheat: int = Field(0, ge=0, le=10000)
    best_depth: float | None = None
    side: str | None = None
    reps: list = Field(default_factory=list, max_length=5000)

    @field_validator("exercise")
    @classmethod
    def known_exercise(cls, value):
        if value not in core.EXERCISES:
            raise ValueError(f"unknown exercise '{value}', use one of {sorted(core.EXERCISES)}")
        return value

    @field_validator("patient")
    @classmethod
    def clean_patient(cls, value):
        if not value.strip():
            raise ValueError("patient must not be blank")
        return value.strip()

    @field_validator("side")
    @classmethod
    def known_side(cls, value):
        if value not in (None, "left", "right", "both"):
            raise ValueError("side must be left, right or both")
        return value


def store():
    from cloud.storage import session_store
    return session_store(data_dir())


def check_api_key(x_api_key: str | None = Header(None)):
    """Only when REMOTION_API_KEY is set: writes need the same key in the X-API-Key header."""
    expected = os.environ.get("REMOTION_API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(401, "missing or wrong X-API-Key")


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
                  side: str | None = Form(None), encoder=Depends(encoder_dep)):
    content = await file.read()
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(413, "file too large (max 20 MB)")
    if side not in (None, "", "left", "right"):
        raise HTTPException(400, "side must be left or right")
    return bad_input(core.analyze_session, content, exercise, patient, target, encoder,
                     data_dir() / "references", side or None)


@app.get("/patients")
def patients():
    names = {}
    for s in store().load():
        name = str(s.get("patient") or "").strip()
        if name:
            names.setdefault(name.lower(), name)
    return sorted(names.values(), key=str.lower)


@app.get("/sessions/{patient}")
def sessions(patient: str):
    return store().load(patient)


@app.post("/sessions", status_code=201, dependencies=[Depends(check_api_key)])
def save_session(summary: SessionSummary):
    s = store()
    name = s.save(summary.model_dump())
    return {"saved": name, "storage": s.kind}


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
