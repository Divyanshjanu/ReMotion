"""
ReMotion - record a labelled exercise session.

Every frame is saved to data/raw/<exercise>_<date>_<time>.csv with the current
label, the knee angles and trunk lean (MediaPipe world 3D) and all 33 world
landmarks. Keys:

    C = calibrate lean (stand straight first; press once)
    0 = idle        (standing, resting, walking into place)
    1 = correct     (doing the exercise properly)
    2 = incorrect   (half reps, knees caving in, too fast)
    3 = cheat       (leaning or twisting to make the rep easier)
    Q = stop and save

Run from the ReMotion folder:
    python -m experiments.record_session squat                  # OAK-D Pro
    python -m experiments.record_session squat --camera webcam  # laptop camera
"""
import argparse

import cv2

from model.recorder import LABELS, SessionRecorder
from vision.body import BodyTracker
from vision.camera import open_camera

LABEL_COLORS = {"idle": (200, 200, 200), "correct": (0, 255, 0),
                "incorrect": (0, 200, 255), "cheat": (0, 0, 255)}


def main(exercise="squat", camera="oak"):
    recorder = SessionRecorder(exercise)
    print(f"Recording to {recorder.path}")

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

            if body is not None:
                recorder.write(body.world_landmarks, body.left_knee, body.right_knee, body.trunk_lean)
            else:
                recorder.write(None)

            # Big coloured banner so you always know what label is being saved
            color = LABEL_COLORS[recorder.label]
            cv2.rectangle(frame, (0, 0), (w, 60), color, -1)
            cv2.putText(frame, f"REC {exercise} | {recorder.label.upper()} | frames {recorder.frame}"
                               f"{'' if tracker.calibrated else ' | press C standing'}",
                        (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
            cv2.putText(frame, "C calibrate  0 idle  1 correct  2 incorrect  3 cheat  Q save",
                        (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow("ReMotion - Recorder", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                print("Lean calibrated." if tracker.calibrate(body) else
                      "Calibration failed: stand so hips and shoulders are visible.")
            elif chr(key) in LABELS:
                recorder.set_label(chr(key))

    cv2.destroyAllWindows()
    print(f"Saved {recorder.frame} frames to {recorder.close()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exercise", nargs="?", default="squat")
    parser.add_argument("--camera", choices=["oak", "webcam"], default="oak")
    args = parser.parse_args()
    main(args.exercise, args.camera)
