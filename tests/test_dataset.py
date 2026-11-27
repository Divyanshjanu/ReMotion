"""Unit tests for model/dataset.py. Run with: python -m pytest"""
import numpy as np

from model.dataset import CLASSES, NUM_FEATURES, build_dataset, load_session, make_windows
from model.recorder import SessionRecorder


class FakeLandmark:
    def __init__(self, x, y, z=0.0, v=0.9):
        self.x, self.y, self.z, self.visibility = x, y, z, v


def fake_body(shift=0.0):
    """33 landmarks with shoulders 0.2 apart and hips at y = 0.5."""
    lms = [FakeLandmark(0.5 + shift, 0.5) for _ in range(33)]
    lms[11], lms[12] = FakeLandmark(0.4 + shift, 0.3), FakeLandmark(0.6 + shift, 0.3)
    lms[23], lms[24] = FakeLandmark(0.45 + shift, 0.5), FakeLandmark(0.55 + shift, 0.5)
    return lms


def record(tmp_path, plan):
    """plan = [(label_key, n_frames), ...] -> path of a recorded CSV."""
    rec = SessionRecorder("squat", out_dir=tmp_path)
    for key, n in plan:
        rec.set_label(key)
        for _ in range(n):
            rec.write(fake_body(), 170, 168, 5)
    return rec.close()


def test_features_have_right_shape(tmp_path):
    features, labels = load_session(record(tmp_path, [("1", 10)]))
    assert features.shape == (10, NUM_FEATURES)
    assert (labels == CLASSES.index("correct")).all()


def test_position_does_not_matter(tmp_path):
    rec = SessionRecorder("squat", out_dir=tmp_path)
    rec.write(fake_body(0.0), 170, 168, 5)
    rec.write(fake_body(0.3), 170, 168, 5)   # same pose, standing further right
    features, _ = load_session(rec.close())
    assert np.allclose(features[0], features[1])


def test_missing_frames_are_filled(tmp_path):
    rec = SessionRecorder("squat", out_dir=tmp_path)
    rec.write(fake_body(), 170, 168, 5)
    rec.write(None)
    features, _ = load_session(rec.close())
    assert not np.isnan(features).any()
    assert np.allclose(features[0], features[1])


def test_mixed_windows_are_skipped():
    features = np.zeros((60, NUM_FEATURES))
    labels = np.array([1] * 30 + [3] * 30)
    X, y = make_windows(features, labels, window=30, stride=5)
    # Only the pure windows at the very start and very end survive
    assert set(y.tolist()) == {1, 3}
    assert X.shape[1:] == (30, NUM_FEATURES)


def test_build_dataset_combines_files(tmp_path):
    record(tmp_path, [("1", 40)])
    record(tmp_path, [("3", 40)])
    X, y = build_dataset(str(tmp_path / "*.csv"), window=30, stride=5)
    assert len(X) == len(y) == 6
    assert sorted(set(y.tolist())) == [1, 3]


def squat_features(depth_angle, frames=40, stand=170):
    """Fake features for one rep: knee goes from standing down to depth and back."""
    from model.dataset import NUM_FEATURES
    phase = np.sin(np.linspace(0, np.pi, frames))
    knee = stand - (stand - depth_angle) * phase
    f = np.zeros((frames, NUM_FEATURES))
    f[:, 0] = f[:, 1] = knee / 180.0
    return f


def test_find_reps_and_resample():
    from model.dataset import REP_SIZE, make_rep_samples
    standing = squat_features(170, frames=20)
    feats = np.concatenate([standing, squat_features(90), standing, squat_features(140), standing])
    labels = np.array([0] * 20 + [1] * 40 + [0] * 20 + [2] * 40 + [0] * 20)
    X, y = make_rep_samples(feats, labels)
    reps = [lab for lab in y.tolist() if lab != 0]
    assert reps == [1, 2]                       # one full squat, one half squat
    assert X.shape[1:] == (REP_SIZE, X.shape[2])
    # Every rep sample contains its deepest point
    full = X[y.tolist().index(1)]
    assert full[:, 0].min() * 180 < 95


def test_short_dips_are_ignored():
    from model.dataset import find_reps
    knee = np.array([170] * 10 + [150] * 3 + [170] * 10, dtype=float)
    assert find_reps(knee) == []
