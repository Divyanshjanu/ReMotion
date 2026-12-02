"""
ReMotion - the physio records the patient's reference reps (in the clinic).

The patient does a few correct reps while the physio watches. ReMotion saves them
to data/references/<patient>/<exercise>.npz; at home every rep is compared with
them (model/reference.py). Works for every exercise in therapy/exercises.py.

Keys:
    S = start (after a countdown, so the patient can get into place; stand straight:
        the trunk lean is calibrated at the end of the countdown)
    R = throw the captured reps away and start again
    Q = quit (saves only if all reps were captured)

Run from the ReMotion folder:
    python -m experiments.record_reference --patient ravi --exercise squat
    python -m experiments.record_reference --patient ravi --exercise arm_raise --side left --camera webcam
"""
import argparse
import time

import cv2
import numpy as np

from model.predict import live_features
from model.reference import Reference, RepSegmenter
from therapy.exercises import EXERCISES, get_exercise
from vision.body import BodyTracker
from vision.camera import open_camera
from vision.exercise_angles import exercise_angle
from vision.pose3d import world_points


def main(patient, exercise_key, reps=3, side=None, camera="oak", delay=5.0):
    exercise = get_exercise(exercise_key)
    segmenter = RepSegmenter(exercise)
    captured, peaks = [], []
    start_at, capturing, saved = None, False, None

    with open_camera(camera) as cam, BodyTracker() as tracker:
        while True:
            frame, _ = cam.read()
            if frame is None:
                print("Could not read from camera.")
                break
            frame = frame.copy()
            h, w = frame.shape[:2]
            body = tracker.process(frame)
            tracker.draw(frame, body)

            if start_at and time.time() >= start_at:
                ok = tracker.calibrate(body)
                print("Lean calibrated." if ok else "Calibration failed (hips/shoulders not visible).")
                start_at, capturing = None, True

            angle = None
            if body is not None:
                angle = exercise_angle(exercise, world_points(body.results.pose_world_landmarks), side)
                feats = live_features(body.world_landmarks, body.left_knee, body.right_knee, body.trunk_lean)
                done = segmenter.update(feats, angle)
                if done and capturing and saved is None:
                    rep, peak = done
                    captured.append(rep)
                    peaks.append(None if peak is None else round(peak, 1))
                    print(f"Reference rep {len(captured)}/{reps} captured (best {peak:.0f} deg)")
                    if len(captured) >= reps:
                        saved = Reference(patient, exercise.key, np.stack(captured), peaks, side).save()
                        print(f"Saved {saved}")

            # Status banner
            if saved:
                status, color = f"SAVED {len(captured)} reps - press Q", (0, 255, 0)
            elif start_at:
                status, color = f"GET READY, stand straight: {start_at - time.time():.0f}", (0, 200, 255)
            elif capturing:
                status, color = f"Do a correct {exercise.name}: rep {len(captured) + 1} of {reps}", (0, 255, 255)
            else:
                status, color = "Press S to start", (200, 200, 200)
            cv2.rectangle(frame, (0, 0), (w, 60), color, -1)
            cv2.putText(frame, f"REFERENCE {patient} | {status}", (20, 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            if angle is not None:
                cv2.putText(frame, f"{exercise.angle}: {angle:.0f} deg", (20, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.putText(frame, "S start   R redo   Q quit", (20, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("ReMotion - Physio reference", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s") and not capturing and saved is None:
                start_at = time.time() + delay
            if key == ord("r"):
                captured, peaks, saved, capturing = [], [], None, False
                print("Cleared. Press S to start again.")

    cv2.destroyAllWindows()
    if saved is None:
        print(f"Not saved: only {len(captured)} of {reps} reps captured.")
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Record a patient's reference reps with the physio")
    parser.add_argument("--patient", required=True)
    parser.add_argument("--exercise", required=True, choices=list(EXERCISES))
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--side", choices=["left", "right"], default=None)
    parser.add_argument("--camera", choices=["oak", "webcam"], default="oak")
    parser.add_argument("--delay", type=float, default=5.0)
    args = parser.parse_args()
    main(args.patient, args.exercise, args.reps, args.side, args.camera, args.delay)
