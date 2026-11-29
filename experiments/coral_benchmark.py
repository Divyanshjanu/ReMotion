"""
ReMotion - speed test: 1D-CNN on the CPU vs on the Coral USB TPU.

Runs the same rep samples through three model files and reports the average
time per rep and how often each model agrees with the float model:
    remotion_1dcnn_float.tflite          CPU, float32
    remotion_1dcnn_int8.tflite           CPU, int8
    remotion_1dcnn_tpu_int8.tflite       CPU, int8, Edge TPU friendly layers
    remotion_1dcnn_tpu_int8_edgetpu.tflite  Coral Edge TPU (compiled from the file above)

Run from the ReMotion folder (Coral plugged in):
    python -m experiments.coral_benchmark --data "data/old_2d/squat_*.csv"
    python -m experiments.coral_benchmark --runs 500 --no-coral

Use --data with real recordings: the int8 models were calibrated on real reps,
so random inputs outside that range make the agreement numbers meaningless.
Random inputs are only good for measuring speed.
"""
import argparse
import glob
import time

import numpy as np

from model.dataset import NUM_FEATURES, REP_SIZE, load_session, make_rep_samples
from model.predict import MODEL_PATH
from model.tflite_model import TFLiteModel

SAVE_DIR = MODEL_PATH.parent
MODELS = [
    ("CPU float32", SAVE_DIR / "remotion_1dcnn_float.tflite", False),
    ("CPU int8", SAVE_DIR / "remotion_1dcnn_int8.tflite", False),
    ("CPU int8 TPU-ver", SAVE_DIR / "remotion_1dcnn_tpu_int8.tflite", False),
    ("Coral Edge TPU", SAVE_DIR / "remotion_1dcnn_tpu_int8_edgetpu.tflite", True),
]


def time_model(model, samples, warmup=5):
    """Average milliseconds per rep (one rep = one 30-frame sample)."""
    for s in samples[:warmup]:
        model.predict_one(s)          # first runs load the model onto the device
    start = time.perf_counter()
    preds = [model.predict_one(s) for s in samples]
    elapsed = time.perf_counter() - start
    return elapsed / len(samples) * 1000, np.stack(preds)


def real_samples(pattern, runs, seed=0):
    """Real rep samples from recordings, repeated if needed to reach `runs`."""
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No recordings match {pattern}.")
    X = np.concatenate([make_rep_samples(*load_session(p))[0] for p in paths]).astype(np.float32)
    idx = np.random.default_rng(seed).integers(0, len(X), size=runs)
    return X[idx], len(X)


def main(runs=200, use_coral=True, data=None, seed=0):
    if data:
        samples, n_real = real_samples(data, runs, seed)
        source = f"{n_real} real reps from {data}"
    else:
        samples = np.random.default_rng(seed).normal(
            scale=0.5, size=(runs, REP_SIZE, NUM_FEATURES)).astype(np.float32)
        source = "random inputs (speed only; agreement not meaningful)"

    results, reference = [], None
    for name, path, edgetpu in MODELS:
        if edgetpu and not use_coral:
            continue
        if not path.exists():
            print(f"{name:16s} skipped: {path} not found")
            continue
        try:
            model = TFLiteModel(path, edgetpu=edgetpu)
        except (ValueError, RuntimeError, OSError) as err:
            print(f"{name:16s} could not start: {err}")
            continue
        ms, probs = time_model(model, samples)
        labels = probs.argmax(axis=1)
        if reference is None:
            reference = labels
        results.append((name, ms, float((labels == reference).mean())))

    print(f"\n{runs} runs, input {REP_SIZE} frames x {NUM_FEATURES} features, {source}\n")
    print(f"{'Model':16s} {'ms / rep':>9s} {'reps / s':>9s} {'agrees with float':>18s}")
    for name, ms, agree in results:
        print(f"{name:16s} {ms:9.3f} {1000 / ms:9.0f} {agree:17.1%}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--no-coral", action="store_true", help="CPU models only")
    parser.add_argument("--data", help='real recordings, e.g. "data/old_2d/squat_*.csv"')
    args = parser.parse_args()
    main(args.runs, use_coral=not args.no_coral, data=args.data)
