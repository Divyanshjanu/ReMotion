"""
ReMotion - live AI coach (camera + trained 1D-CNN).

After every squat the 1D-CNN judges the whole rep and shows
CORRECT / INCORRECT / CHEAT with its confidence. Angles come from MediaPipe
world 3D. Press C once while standing straight to calibrate lean.

Train a model first:  python -m model.train_1dcnn
Run from the ReMotion folder:
    python -m experiments.live_ai_coach                  # OAK-D Pro
    python -m experiments.live_ai_coach --camera webcam
Press Q to quit.
"""
import argparse

import cv2

from model.predict import RepClassifier, live_features, load_model_info
from vision.angles import symmetry_index
from vision.body import BodyTracker
from vision.camera import open_camera

GREEN, RED, ORANGE, WHITE, GREY = (0, 255, 0), (0, 0, 255), (0, 200, 255), (255, 255, 255), (180, 180, 180)
VERDICT = {"correct": ("GOOD REP", GREEN), "incorrect": ("GO DEEPER", ORANGE),
           "cheat": ("DON'T LEAN", RED), "idle": ("...", GREY)}


def show(frame, text, y, color, scale=0.8):
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def fmt(v, unit=" deg"):
    return f"{v:5.1f}{unit}" if v is not None else "--"


def main(camera="oak"):
    coach = RepClassifier()
    info = load_model_info()
    if info:
        print(f"Loaded model (validation accuracy {info.get('val_accuracy', 0):.0%})")

    last = None
    with open_camera(camera) as cam, BodyTracker() as tracker:
        while True:
            frame, _ = cam.read()
            if frame is None:
                print("Could not read from camera.")
                break
            frame = frame.copy()
            h, w = frame.shape[:2]
            body = tracker.process(frame)

            if body is None:
                show(frame, "No person detected", 40, RED)
            else:
                tracker.draw(frame, body)
                result = coach.update(live_features(body.world_landmarks, body.left_knee,
                                                    body.right_knee, body.trunk_lean), body.knee)
                if result:
                    last = result
                show(frame, f"Left knee:  {fmt(body.left_knee)}", 40, GREEN)
                show(frame, f"Right knee: {fmt(body.right_knee)}", 75, GREEN)
                if body.left_knee is not None and body.right_knee is not None:
                    show(frame, f"Symmetry gap: {symmetry_index(body.left_knee, body.right_knee):4.1f} %",
                         110, WHITE)
                show(frame, f"Trunk lean: {fmt(body.trunk_lean)}"
                            f"{'' if tracker.calibrated else '  (press C standing)'}", 145, WHITE)
                c = coach.summary()
                show(frame, f"Good: {c['correct']}  Shallow: {c['incorrect']}  Cheat: {c['cheat']}",
                     185, ORANGE)

            if last:
                text, color = VERDICT[last[0]]
                cv2.putText(frame, f"{text}  ({last[1]:.0%})", (20, h - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 4)

            cv2.imshow("ReMotion - AI Coach", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                print("Lean calibrated." if tracker.calibrate(body) else "Calibration failed.")

    cv2.destroyAllWindows()
    print("Session summary:", coach.summary())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", choices=["oak", "webcam"], default="oak")
    main(parser.parse_args().camera)
