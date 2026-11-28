"""Export a tiny untrained 1D-CNN to TFLite and check it still matches Keras."""
import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from model.dataset import CLASSES, NUM_FEATURES, REP_SIZE
from model.export_tflite import to_float, to_int8
from model.predict import RepClassifier
from model.tflite_model import TFLiteModel
from model.train_1dcnn import build_model


@pytest.fixture(scope="module")
def model_and_samples():
    tf.keras.utils.set_random_seed(0)
    model = build_model()
    samples = np.random.default_rng(0).normal(size=(40, REP_SIZE, NUM_FEATURES)).astype(np.float32)
    return model, samples


def test_float_tflite_matches_keras(tmp_path, model_and_samples):
    model, samples = model_and_samples
    path = tmp_path / "m.tflite"
    path.write_bytes(to_float(model))
    lite = TFLiteModel(path)
    np.testing.assert_allclose(lite(samples[:5]), model(samples[:5]).numpy(), atol=1e-4)


def test_int8_tflite_is_int8_and_gives_probabilities(tmp_path, model_and_samples):
    model, samples = model_and_samples
    path = tmp_path / "m_int8.tflite"
    path.write_bytes(to_int8(model, samples))
    lite = TFLiteModel(path)
    assert lite.inp["dtype"] == np.int8 and lite.out["dtype"] == np.int8
    probs = lite(samples[:5])
    assert probs.shape == (5, len(CLASSES))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=0.05)


def test_rep_classifier_accepts_tflite_model(tmp_path, model_and_samples):
    model, _ = model_and_samples
    path = tmp_path / "m.tflite"
    path.write_bytes(to_float(model))
    coach = RepClassifier(model=TFLiteModel(path))
    feats = np.zeros(NUM_FEATURES)
    for knee in [170] + [120] * 12:
        assert coach.update(feats, knee) is None
    label, conf = coach.update(feats, 170)
    assert label in CLASSES and 0 <= conf <= 1


def test_edgetpu_friendly_copy_gives_same_answers(tmp_path, model_and_samples):
    from model.export_tflite import edgetpu_friendly
    model, samples = model_and_samples
    tpu = edgetpu_friendly(model)
    scores = tpu(samples[:8]).numpy()
    probs = tf.nn.softmax(scores).numpy()
    np.testing.assert_allclose(probs, model(samples[:8]).numpy(), atol=1e-5)

    path = tmp_path / "tpu.tflite"
    path.write_bytes(to_float(tpu))
    lite = TFLiteModel(path)
    assert lite.outputs_scores
    np.testing.assert_allclose(lite(samples[:5]), model(samples[:5]).numpy(), atol=1e-4)


def test_tpu_export_uses_one_scale_per_weight_tensor(tmp_path, model_and_samples):
    from model.export_tflite import edgetpu_friendly
    model, samples = model_and_samples
    path = tmp_path / "tpu_int8.tflite"
    path.write_bytes(to_int8(edgetpu_friendly(model), samples, per_channel=False))
    interp = tf.lite.Interpreter(str(path))
    weights = [t for t in interp.get_tensor_details()
               if t["dtype"] == np.int8 and len(t["shape"]) >= 2 and "keras_tensor" not in t["name"]
               and t["quantization_parameters"]["scales"].size > 0]
    assert weights and all(t["quantization_parameters"]["scales"].size == 1 for t in weights)
