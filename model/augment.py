"""
ReMotion - data augmentation for rep samples.

With only a few recordings, each real rep is turned into several slightly
different training samples. Every change keeps the label true:
  - mirror:     swap left and right (a good squat is still good when mirrored)
  - time warp:  move a little faster at the start and slower at the end, or the reverse
  - scale:      slightly bigger or smaller body proportions
  - noise:      small jitter, like a shaky pose estimate

Augmentation is applied to TRAINING data only, never to validation data.

Feature layout (from model/dataset.py):
  0 left knee, 1 right knee, 2 trunk lean, then 33 landmarks x (x, y, z)
"""
import numpy as np

from model.dataset import NUM_FEATURES

N_ANGLES = 3
# MediaPipe landmark pairs that swap when the body is mirrored
MIRROR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
                (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]


def _landmarks(sample):
    """View of the landmark part as [frames, 33, 3]."""
    return sample[:, N_ANGLES:].reshape(len(sample), -1, 3)


def mirror(sample):
    """Swap the left and right sides of the body."""
    out = sample.copy()
    out[:, [0, 1]] = out[:, [1, 0]]                 # left knee <-> right knee
    lms = _landmarks(out)
    lms[:, :, 0] *= -1                              # flip x around the hip centre
    for a, b in MIRROR_PAIRS:
        lms[:, [a, b]] = lms[:, [b, a]]
    return out


def time_warp(sample, rng, strength=0.25):
    """Speed the movement up at one end and slow it down at the other."""
    frames = len(sample)
    gamma = np.exp(rng.uniform(-strength, strength))
    src = np.linspace(0, 1, frames) ** gamma * (frames - 1)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, frames - 1)
    frac = (src - lo)[:, None]
    return sample[lo] * (1 - frac) + sample[hi] * frac


def scale(sample, rng, amount=0.1):
    """Make the body slightly bigger or smaller. Angles do not change."""
    out = sample.copy()
    _landmarks(out)[:] *= rng.uniform(1 - amount, 1 + amount)
    return out


def jitter(sample, rng, sigma=0.01):
    """Add small random noise to every value."""
    return sample + rng.normal(0, sigma, sample.shape)


def augment_one(sample, rng):
    """One random variation of a single sample."""
    out = sample
    if rng.random() < 0.5:
        out = mirror(out)
    out = time_warp(out, rng)
    out = scale(out, rng)
    return jitter(out, rng)


def augment_dataset(X, y, copies=5, seed=0):
    """Return the original samples plus 'copies' random variations of each."""
    if copies <= 0 or len(X) == 0:
        return X, y
    rng = np.random.default_rng(seed)
    extra = np.stack([augment_one(x, rng) for x in X for _ in range(copies)])
    X_all = np.concatenate([X, extra]).astype(np.float32)
    y_all = np.concatenate([y, np.repeat(y, copies)])
    assert X_all.shape[2] == NUM_FEATURES
    return X_all, y_all
