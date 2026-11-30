import numpy as np
import pytest

from model import intellirehab
from model.dataset import NUM_FEATURES


def write_rep(path, frames=20, bend=0.0):
    """Fake Kinect file: standing person (y up, left side at negative x like real Kinect)."""
    base = {"SpineBase": (0, 0, 2), "SpineMid": (0, .3, 2), "Neck": (0, .6, 2), "Head": (0, .75, 2),
            "ShoulderLeft": (-.2, .55, 2), "ShoulderRight": (.2, .55, 2), "ElbowLeft": (-.25, .3, 2),
            "ElbowRight": (.25, .3, 2), "WristLeft": (-.27, .05, 2), "WristRight": (.27, .05, 2),
            "HandLeft": (-.27, 0, 2), "HandRight": (.27, 0, 2), "HipLeft": (-.1, 0, 2),
            "HipRight": (.1, 0, 2), "KneeLeft": (-.1, -.45, 2), "KneeRight": (.1, -.45, 2),
            "AnkleLeft": (-.1, -.9, 2), "AnkleRight": (.1, -.9, 2), "FootLeft": (-.1, -.95, 1.9),
            "FootRight": (.1, -.95, 1.9), "SpineShoulder": (0, .55, 2), "HandTipLeft": (-.27, -.05, 2),
            "ThumbLeft": (-.25, 0, 2), "HandTipRight": (.27, -.05, 2), "ThumbRight": (.25, 0, 2)}
    lines = []
    for t in range(frames):
        pts = dict(base)
        pts["KneeLeft"] = (-.1, -.45, 2 - bend * np.sin(np.pi * t / frames))
        lines.append(",".join(f"{v:.4f}" for j in intellirehab.KINECT for v in pts[j]))
    path.write_text("\n".join(lines) + "\n")


def test_parse_name():
    info = intellirehab.parse_name("101_18_4_3_2_wheelchair.txt")
    assert info == {"subject": "101", "gesture": 4, "rep": 3, "label": 2, "position": "wheelchair"}


def test_axes_match_mediapipe(tmp_path):
    write_rep(tmp_path / "1_1_0_1_1_stand.txt")
    X = intellirehab.rep_sample(tmp_path / "1_1_0_1_1_stand.txt")
    assert X.shape == (30, NUM_FEATURES) and not np.isnan(X).any()
    lm = X[0, 3:].reshape(33, 3)
    assert lm[11, 0] > lm[12, 0]          # MediaPipe: person's left shoulder at larger x
    assert lm[0, 1] < 0 < lm[27, 1]       # y points down: head above hips, ankles below
    assert X[0, 0] * 180 == pytest.approx(180, abs=1)   # straight knee
    assert X[0, 2] * 180 == pytest.approx(0, abs=1)     # upright trunk


def test_load_skips_undecided_and_untracked(tmp_path):
    write_rep(tmp_path / "1_1_0_1_1_stand.txt")
    write_rep(tmp_path / "1_1_0_2_2_stand.txt", bend=0.3)
    write_rep(tmp_path / "1_1_0_3_3_stand.txt")
    write_rep(tmp_path / "2_1_5_1_1_chair.txt")
    (tmp_path / "2_1_5_2_1_chair.txt").write_text("0," * 75 + "\n")   # too short
    X, g, c, s = intellirehab.load(tmp_path)
    assert len(X) == 3 and list(c) == [1, 0, 1] and list(g) == [0, 0, 5]


def test_untracked_joint_does_not_crash():
    pts = np.zeros((33, 3))
    feats = intellirehab.frame_features(pts)
    assert np.isnan(feats[:3]).all()


def test_pretrain_targets_and_split():
    from model.pretrain import split_subjects, targets
    assert list(targets(np.array([0, 8]), np.array([1, 0]))) == [1, 16]
    subject = np.array(["a", "a", "b", "c", "d", "e"])
    train, test = split_subjects(subject)
    assert not set(subject[train]) & set(subject[test])
