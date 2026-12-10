# ReMotion API + Streamlit app in one image (two services: see docker-compose.yml).
# Model: model/saved_models/rep_encoder.tflite (+ .json with the threshold), run with LiteRT.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    REMOTION_DATA=/app/data PORT=8000 REMOTION_TZ=America/Toronto
WORKDIR /app

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# Only what the services need: no recordings, no public dataset, no Keras files
COPY service/ service/
COPY app/ app/
COPY .streamlit/ .streamlit/
COPY model/__init__.py model/dataset.py model/embedding.py model/reference.py model/recorder.py \
     model/session_reps.py model/tflite_model.py model/
COPY model/saved_models/rep_encoder.tflite model/saved_models/rep_encoder.json model/saved_models/
COPY vision/__init__.py vision/angles.py vision/pose3d.py vision/exercise_angles.py vision/
COPY therapy/ therapy/
COPY cloud/__init__.py cloud/session.py cloud/upload.py cloud/storage.py cloud/
RUN mkdir -p /app/data/sessions /app/data/references \
    && useradd --create-home remotion && chown -R remotion /app
USER remotion

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health', timeout=4)"
# Default: the API. Cloud platforms set PORT; the Streamlit service overrides this command.
CMD ["sh", "-c", "uvicorn service.api:app --host 0.0.0.0 --port ${PORT}"]
