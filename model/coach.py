"""
ReMotion - the coach that judges every rep in the game. Two kinds, same interface:

    ReferenceCoach  any exercise: explicit cheat checks first (forward lean, shoulder
                    twist), then form (compared with the physio's reference reps) and
                    range of motion (the level's target angle)
    CnnCoach        squat only, no reference needed: the 1D-CNN trained on our recordings

update(body, target) is called every frame and returns a RepResult when a rep ends.
"""
from dataclasses import dataclass

from model.predict import live_features
from vision.angles import robust_high, robust_low
from vision.exercise_angles import exercise_angle
from vision.pose3d import world_points


@dataclass
class RepResult:
    label: str                 # correct / incorrect / cheat / form / idle
    confidence: float
    best: float | None         # best angle of the rep
    min_left: float | None = None
    min_right: float | None = None
    max_trunk: float | None = None
    distance: float | None = None
    part: str | None = None
    message: str | None = None


class _Buffers:
    """Knee and trunk angles seen during the rep in progress (for the physio's summary)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.left, self.right, self.trunk = [], [], []

    def add(self, body):
        self.left.append(body.left_knee)
        self.right.append(body.right_knee)
        self.trunk.append(body.trunk_lean)

    def summary(self):
        return robust_low(self.left), robust_low(self.right), robust_high(self.trunk)


def _features(body):
    return live_features(body.world_landmarks, body.left_knee, body.right_knee, body.trunk_lean)


class ReferenceCoach:
    kind = "reference"

    def __init__(self, exercise, judge, side=None):
        from model.reference import RepSegmenter
        self.exercise, self.judge, self.side = exercise, judge, side
        self.segmenter = RepSegmenter(exercise)
        self.buffers = _Buffers()
        self.angle = None

    def update(self, body, target):
        self.angle = exercise_angle(self.exercise, world_points(body.results.pose_world_landmarks), self.side)
        if self.exercise.in_rep(self.angle):
            self.buffers.add(body)
        done = self.segmenter.update(_features(body), self.angle)
        if done is None:
            return None
        rep, best = done
        verdict = self.judge.judge(rep)
        left, right, trunk = self.buffers.summary()
        self.buffers.reset()
        reached = self.exercise.reached(best, target)
        cheat = getattr(self.judge, "cheat", None)
        reason, cheat_part = cheat.check(rep) if cheat is not None else (None, None)
        if reason:
            confidence = max(0.0, 1.0 - verdict.distance / (2 * verdict.threshold))
            return RepResult("cheat", confidence, best, left, right, trunk, verdict.distance,
                             cheat_part, reason)
        if not verdict.form_ok:
            label, message = "form", f"Check your {verdict.part}"
        elif not reached:
            label = "incorrect"
            message = "Go a little deeper" if self.exercise.lower_is_better else "Go a little higher"
        else:
            label, message = "correct", None
        confidence = max(0.0, 1.0 - verdict.distance / (2 * verdict.threshold))
        return RepResult(label, confidence, best, left, right, trunk, verdict.distance, verdict.part, message)


class CnnCoach:
    kind = "cnn"

    def __init__(self, exercise, classifier=None):
        from model.predict import RepClassifier
        self.exercise = exercise
        self.classifier = classifier or RepClassifier()
        self.buffers = _Buffers()
        self.angle = None

    def update(self, body, target):
        self.angle = body.knee
        if self.exercise.in_rep(self.angle):
            self.buffers.add(body)
        result = self.classifier.update(_features(body), self.angle)
        if result is None:
            return None
        label, confidence = result
        left, right, trunk = self.buffers.summary()
        self.buffers.reset()
        best = min(v for v in (left, right) if v is not None) if (left or right) else None
        return RepResult(label, confidence, best, left, right, trunk)


def make_coach(exercise, patient, judge="auto", side=None, encoder=None, strictness=1.0):
    """
    Pick the coach for one exercise. judge: 'auto' (reference if the physio recorded one,
    else the CNN for squats), 'reference' or 'cnn'. Returns (coach, reason) or (None, reason).
    """
    from model.reference import RepJudge, load_reference
    reference = load_reference(patient, exercise.key) if judge in ("auto", "reference") else None
    if reference is not None:
        if encoder is None:
            from model.embedding import Encoder
            encoder = Encoder()
        coach = ReferenceCoach(exercise, RepJudge(reference, encoder, strictness=strictness),
                               side=side if side in ("left", "right") else reference.side)
        return coach, f"{exercise.name}: compared with the physio's reference ({reference.created})"
    if judge in ("auto", "cnn") and exercise.has_cnn:
        from model.predict import ModelUnavailable
        try:
            return CnnCoach(exercise), f"{exercise.name}: judged by the 1D-CNN"
        except ModelUnavailable as err:
            return None, f"{exercise.name}: {err}"
    return None, (f"{exercise.name}: no reference yet. Physio: python -m experiments.record_reference "
                  f"--patient {patient} --exercise {exercise.key}")
