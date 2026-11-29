"""
ReMotion - simple smoothing for live joint angles.

A rolling median over the last few frames: one bad frame (a misplaced keypoint
or a depth hole) cannot move the result, but real movement still comes through
within a few frames.
"""
from collections import defaultdict, deque

import numpy as np


class RollingMedian:
    def __init__(self, window=5):
        self.window = window
        self.history = defaultdict(lambda: deque(maxlen=self.window))

    def update(self, name, value):
        """Add one value (None = unknown) and return the smoothed value, or None."""
        self.history[name].append(value)
        known = [v for v in self.history[name] if v is not None]
        return float(np.median(known)) if known else None

    def reset(self):
        self.history.clear()
