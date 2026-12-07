"""
ReMotion - record a labelled exercise session.

Every frame is saved to data/raw/<exercise>_<date>_<time>.csv with the current
label, the knee angles and trunk lean (MediaPipe world 3D) and all 33 world
landmarks. Keys:

    C = calibrate lean (stand straight first; press once)
    0 = idle        (standing, resting, walking into place)
    C, 1, 2 and 3 work after a countdown (default 5 s), so you can walk from the
    laptop to your spot. During the countdown frames are saved as idle.
    1 = correct     (doing the exercise properly)
    2 = incorrect   (half reps, knees caving in, too fast)
    3 = cheat       (leaning or twisting to make the rep easier)
    Q = stop and save

After Q it asks how many reps the person really did (count them by hand while
recording; press Enter to skip). The answers go to data/rep_counts.csv and
experiments/count_check.py compares them with ReMotion's own rep count.

Run from the ReMotion folder:
    python -m experiments.record_session squat --person aseem   # OAK-D Pro
    python -m experiments.record_session squat --camera webcam  # laptop camera
"""
import argparse
import time

import cv2

from model.recorder import LABELS, SessionRecorder
from therapy.exercises import EXERCISES

COUNTS_FILE = "data/rep_counts.csv"


def save_hand_count(path, exercise, person, reps, counts_file=COUNTS_FILE):
    """Append one hand count (all reps the person did in this recording)."""
    import csv
    from pathlib import Path
    counts_file = Path(counts_file)
    new = not counts_file.exists()
    counts_file.parent.mkdir(parents=True, exist_ok=True)
    with open(counts_file, "a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["file", "exercise", "person", "hand_count"])
        writer.writerow([Path(path).name, exercise, person or "", int(reps)])
from vision.body import BodyTracker
from vision.camera import open_camera

LABEL_COLORS = {"idle": (200, 200, 200), "correct": (0, 255, 0),
                "incorrect": (0, 200, 255), "cheat": (0, 0, 255)}


def main(exercise="squat", camera="oak", delay=5.0, person=None):
    recorder = SessionRecorder(exercise, person=person)
    print(f"Recording to {recorder.path}")
    pending, switch_at = None, 0.0     # label waiting for the countdown to finish
    calibrate_at = None                # time to calibrate lean (after walking to the spot)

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

            if calibrate_at and time.time() >= calibrate_at:
                ok = tracker.calibrate(body)
                print("Lean calibrated." if ok else
                      "Calibration failed: stand so hips and shoulders are visible, press C again.")
                calibrate_at = None

            if pending and time.time() >= switch_at:
                recorder.set_label(pending)
                pending = None

            if body is not None:
                recorder.write(body.world_landmarks, body.left_knee, body.right_knee, body.trunk_lean)
            else:
                recorder.write(None)

            # Big coloured banner so you always know what label is being saved
            color = LABEL_COLORS[recorder.label]
            cv2.rectangle(frame, (0, 0), (w, 60), color, -1)
            status = recorder.label.upper()
            if pending:
                status = f"GET READY: {LABELS[pending].upper()} in {switch_at - time.time():.0f}"
            elif calibrate_at:
                status = f"STAND STRAIGHT: calibrating in {calibrate_at - time.time():.0f}"
            cv2.putText(frame, f"REC {exercise} | {status} | frames {recorder.frame}"
                               f"{'' if tracker.calibrated else ' | press C standing'}",
                        (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
            cv2.putText(frame, "C calibrate  0 idle  1 correct  2 incorrect  3 cheat  Q save",
                        (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow("ReMotion - Recorder", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                calibrate_at = time.time() + delay
            elif chr(key) == "0":
                recorder.set_label("0")
                pending = None
            elif chr(key) in LABELS:
                recorder.set_label("0")          # idle while walking to your spot
                pending, switch_at = chr(key), time.time() + delay

    cv2.destroyAllWindows()
    path = recorder.close()
    print(f"Saved {recorder.frame} frames to {path}")
    answer = input("How many reps did the person do in total (hand count)? Enter = skip: ").strip()
    if answer.isdigit():
        save_hand_count(path, exercise, person, int(answer))
        print(f"Hand count saved to {COUNTS_FILE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exercise", nargs="?", default="squat", choices=list(EXERCISES))
    parser.add_argument("--camera", choices=["oak", "webcam"], default="oak")
    parser.add_argument("--delay", type=float, default=5.0,
                        help="seconds between pressing 1/2/3 and the label starting")
    parser.add_argument("--person", default=None,
                        help="who is doing the exercise (goes into the file name)")
    args = parser.parse_args()
    main(args.exercise, args.camera, args.delay, args.person)
