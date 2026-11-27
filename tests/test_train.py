"""Quick checks for model/train_1dcnn.py (no real training). Run with: python -m pytest"""
import numpy as np

from model.dataset import CLASSES, NUM_FEATURES
from model.train_1dcnn import build_model, class_weights, confusion


def test_model_output_shape():
    model = build_model()
    out = model(np.zeros((2, 30, NUM_FEATURES), dtype="float32"))
    assert out.shape == (2, len(CLASSES))
    assert np.allclose(out.numpy().sum(axis=1), 1.0, atol=1e-5)


def test_rare_class_gets_more_weight():
    w = class_weights(np.array([0, 0, 0, 1]))
    assert w[1] > w[0]
    assert w[2] == 0 and w[3] == 0


def test_confusion_matrix():
    m = confusion(np.array([0, 1, 1]), np.array([0, 1, 3]))
    assert m[0, 0] == 1 and m[1, 1] == 1 and m[1, 3] == 1
