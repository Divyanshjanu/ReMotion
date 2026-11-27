"""
ReMotion - live AI coach (webcam + trained 1D-CNN).

After every squat the 1D-CNN judges the whole rep and shows:
    CORRECT / INCORRECT / CHEAT  with the model's confidence.
Knee angles, symmetry gap and trunk lean are shown live as well.

Train a model first:  python -m model.train_1dcnn
Run from the ReMotion folder:  python -m experiments.live_ai_coach
Press Q to quit.
"""
import cv2
import mediapipe as mp

from experiments.live_cheat_detector import fmt, knee, lean, show
from model.predict import RepClassifier, live_features, load_model_info
from vision.angles import symmetry_index

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

GREEN, RED, ORANGE, WHITE, GREY = (0, 255, 0), (0, 0, 255), (0, 200, 255), (255, 255, 255), (180, 180, 180)
VERDICT = {"correct": ("GOOD REP", GREEN),
           "incorrect": ("GO DEEPER", ORANGE),
           "cheat": ("DON'T LEAN", RED),
           "idle": ("...", GREY)}


def main(camera_index=0):
    coach = RepClassifier()
    info = load_model_info()
    if info:
        print(f"Loaded model (validation accuracy {info.get('val_accuracy', 0):.0%})")

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Camera not found. Try main(1) or check camera permission.")
        return

    last = None
    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Could not read from camera.")
                break

            h, w = frame.shape[:2]
            results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if not results.pose_landmarks:
                show(frame, "No person detected", 40, RED)
            else:
                lms = results.pose_landmarks.landmark
                mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

                left, right = knee(lms, "LEFT", w, h), knee(lms, "RIGHT", w, h)
                trunk = lean(lms, w, h)
                knees = [a for a in (left, right) if a is not None]

                result = coach.update(live_features(lms, left, right, trunk),
                                      min(knees) if knees else None)
                if result:
                    last = result

                show(frame, f"Left knee:  {fmt(left)}", 40, GREEN if left else RED)
                show(frame, f"Right knee: {fmt(right)}", 75, GREEN if right else RED)
                if left is not None and right is not None:
                    show(frame, f"Symmetry gap: {symmetry_index(left, right):4.1f} %", 110, WHITE)
                show(frame, f"Trunk lean: {fmt(trunk)}", 145, WHITE)

                counts = coach.summary()
                show(frame, f"Good: {counts['correct']}  Shallow: {counts['incorrect']}  "
                            f"Cheat: {counts['cheat']}", 185, ORANGE, 0.8)

                if not knees:
                    show(frame, "Step back so your full body is visible", 225, RED, 0.6)

            # Big verdict for the last rep, bottom of the screen
            if last:
                text, color = VERDICT[last[0]]
                cv2.putText(frame, f"{text}  ({last[1]:.0%})", (20, h - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 4)

            cv2.imshow("ReMotion - AI Coach", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Session summary:", coach.summary())


if __name__ == "__main__":
    main()
