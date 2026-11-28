"""
ReMotion - export the trained 1D-CNN to TensorFlow Lite for the Coral USB TPU.

Makes three files in model/saved_models/:
    remotion_1dcnn_float.tflite     float32, runs on any CPU (Mac or Raspberry Pi)
    remotion_1dcnn_int8.tflite      full int8, same layers as the Keras model
    remotion_1dcnn_tpu_int8.tflite  full int8, Edge TPU friendly copy -> compile this one

Why a separate Edge TPU copy: the plain int8 model ran on the Coral but gave
different answers from the same model on the CPU. The copy computes exactly the
same thing using layers the Edge TPU handles best:
    - one reshape to (30, 1, 102) at the start, then Conv2D with (k, 1) kernels
      instead of Conv1D (a 4D input with width 1 crashes the Edge TPU compiler)
    - AveragePooling2D over all frames instead of GlobalAveragePooling (MEAN)
    - no softmax inside the model; it outputs raw scores and the softmax is done
      on the CPU (the class with the highest score does not change)
    - per-tensor weight quantization (one int8 scale per layer). Newer TensorFlow
      gives every output channel its own scale, including the final Dense layer;
      the Edge TPU compiler (2020) predates that and silently gives wrong answers.
The trained weights are copied over, so no retraining is needed.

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
TPU_INT8_PATH = SAVE_DIR / "remotion_1dcnn_tpu_int8.tflite"


def load_samples(pattern, limit=300):
    """Real rep samples from recordings, used to calibrate int8 ranges."""
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No recordings match {pattern}.")
    samples = [make_rep_samples(*load_session(p))[0] for p in paths]
    X = np.concatenate(samples).astype(np.float32)
    rng = np.random.default_rng(0)
    return X[rng.permutation(len(X))[:limit]]


def edgetpu_friendly(model):
    """
    Same network as model/train_1dcnn.build_model, rebuilt with 2D layers and
    without the final softmax, with the trained weights copied in.
    """
    if len(model.layers) != 10:
        raise ValueError("This model has the old layer order (BatchNorm after ReLU), which "
                         "gives wrong answers on the Edge TPU. Retrain: python -m model.train_1dcnn")
    conv1, bn1, _relu1, pool1, conv2, bn2, _relu2, _gap, _drop, dense = model.layers
    frames, features = model.input_shape[1:]
    L = tf.keras.layers
    inp = tf.keras.Input(shape=(frames, features), batch_size=1)
    x = L.Reshape((frames, 1, features))(inp)
    x = L.Conv2D(conv1.filters, (conv1.kernel_size[0], 1), padding="same")(x)
    x = L.BatchNormalization()(x)            # folded into the conv by the converter
    x = L.ReLU()(x)
    x = L.MaxPooling2D((pool1.pool_size[0], 1))(x)
    x = L.Conv2D(conv2.filters, (conv2.kernel_size[0], 1), padding="same")(x)
    x = L.BatchNormalization()(x)
    x = L.ReLU()(x)
    x = L.AveragePooling2D((x.shape[1], 1))(x)
    x = L.Flatten()(x)
    out = L.Dense(dense.units)(x)          # raw scores; softmax is applied on the CPU
    tpu = tf.keras.Model(inp, out)

    c1, b1, c2, b2, d = [l for l in tpu.layers if l.weights]
    kernel, bias = conv1.get_weights()
    c1.set_weights([kernel[:, None], bias])          # (k, in, out) -> (k, 1, in, out)
    b1.set_weights(bn1.get_weights())
    kernel, bias = conv2.get_weights()
    c2.set_weights([kernel[:, None], bias])
    b2.set_weights(bn2.get_weights())
    d.set_weights(dense.get_weights())
    return tpu


def converter_for(model):
    """Converter with a fixed batch size of 1 (the Edge TPU needs static shapes)."""
    if model.input_shape[0] == 1:                  # already has a fixed batch size
        return tf.lite.TFLiteConverter.from_keras_model(model)
    inp = tf.keras.Input(shape=model.input_shape[1:], batch_size=1)
    fixed = tf.keras.Model(inp, model(inp, training=False))
    return tf.lite.TFLiteConverter.from_keras_model(fixed)


def to_float(model):
    return converter_for(model).convert()


def to_int8(model, samples, per_channel=True):
    converter = converter_for(model)
    if not per_channel:
        converter._experimental_disable_per_channel = True   # one scale per layer
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    shape = (1, *model.input_shape[1:])
    converter.representative_dataset = lambda: ([s.reshape(shape)] for s in samples)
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
    TPU_INT8_PATH.write_bytes(to_int8(edgetpu_friendly(model), samples, per_channel=False))

    for path in (FLOAT_PATH, INT8_PATH, TPU_INT8_PATH):
        print(f"{path.name:32s} {path.stat().st_size / 1024:6.1f} KB   "
              f"agrees with Keras on {agreement(model, path, samples):.1%} of samples")
    scale = TFLiteModel(INT8_PATH).inp["quantization"][0]
    print(f"int8 input step: {scale:.4f} (should be well below 0.1; large values mean "
          f"outliers in the features)")
    print(f"\nNext: compile {TPU_INT8_PATH.name} for the Edge TPU (Linux / Google Colab).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/squat_*.csv",
                        help="recordings used to calibrate int8 (quote the pattern)")
    main(parser.parse_args().data)
