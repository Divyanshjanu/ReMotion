"""
ReMotion - export the trained 1D-CNN to TensorFlow Lite for the Coral USB TPU.

Makes two files in model/saved_models/:
    remotion_1dcnn_float.tflite   float32, runs on any CPU (Mac or Raspberry Pi)
    remotion_1dcnn_int8.tflite    full int8, the input for the Edge TPU compiler

The Coral only runs int8 models, so we quantize with real recorded reps
(the "representative dataset") to pick good int8 ranges. The script then
checks how often the int8 model agrees with the original Keras model.

Run from the ReMotion folder:
    python -m model.export_tflite
    python -m model.export_tflite --data "data/old_2d/squat_*.csv"
"""
import argparse
import glob

import numpy as np
import tensorflow as tf

from model.dataset import NUM_FEATURES, REP_SIZE, load_session, make_rep_samples
from model.predict import MODEL_PATH
from model.tflite_model import TFLiteModel

SAVE_DIR = MODEL_PATH.parent
FLOAT_PATH = SAVE_DIR / "remotion_1dcnn_float.tflite"
INT8_PATH = SAVE_DIR / "remotion_1dcnn_int8.tflite"


def load_samples(pattern, limit=300):
    """Real rep samples from recordings, used to calibrate int8 ranges."""
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No recordings match {pattern}.")
    samples = [make_rep_samples(*load_session(p))[0] for p in paths]
    X = np.concatenate(samples).astype(np.float32)
    rng = np.random.default_rng(0)
    return X[rng.permutation(len(X))[:limit]]


def converter_for(model):
    """Converter with a fixed batch size of 1 (the Edge TPU needs static shapes)."""
    inp = tf.keras.Input(shape=(REP_SIZE, NUM_FEATURES), batch_size=1)
    fixed = tf.keras.Model(inp, model(inp, training=False))
    return tf.lite.TFLiteConverter.from_keras_model(fixed)


def to_float(model):
    return converter_for(model).convert()


def to_int8(model, samples):
    converter = converter_for(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([s[None]] for s in samples)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def agreement(model, tflite_path, samples):
    """Fraction of samples where the TFLite model picks the same class as Keras."""
    lite = TFLiteModel(tflite_path)
    keras_pred = np.asarray(model(samples, training=False)).argmax(axis=1)
    lite_pred = np.asarray(lite(samples)).argmax(axis=1)
    return float((keras_pred == lite_pred).mean())


def main(data="data/raw/squat_*.csv", model_path=MODEL_PATH):
    model = tf.keras.models.load_model(model_path)
    samples = load_samples(data)
    print(f"Using {len(samples)} real rep samples from {data}")

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    FLOAT_PATH.write_bytes(to_float(model))
    INT8_PATH.write_bytes(to_int8(model, samples))

    for path in (FLOAT_PATH, INT8_PATH):
        print(f"{path.name:32s} {path.stat().st_size / 1024:6.1f} KB   "
              f"agrees with Keras on {agreement(model, path, samples):.1%} of samples")
    print(f"\nNext: compile {INT8_PATH.name} for the Edge TPU (Linux / Google Colab).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/squat_*.csv",
                        help="recordings used to calibrate int8 (quote the pattern)")
    main(parser.parse_args().data)
