"""
ReMotion - record a labelled exercise session (webcam).

Every frame is saved to data/raw/<exercise>_<date>_<time>.csv with the
current label. Press a number key to change what you are recording:

    0 = idle        (standing, resting, walking into place)
    1 = correct     (doing the exercise properly)
    2 = incorrect   (half reps, knees caving in, too fast)
    3 = cheat       (leaning or twisting to make the rep easier)
    Q = stop and save

Run from the ReMotion folder:
    python -m experiments.record_session squat
"""
import sys

import cv2
import mediapipe as mp

from experiments.live_cheat_detector import knee, lean
from model.recorder import LABELS, SessionRecorder

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

LABEL_COLORS = {"idle": (200, 200, 200), "correct": (0, 255, 0),
                "incorrect": (0, 200, 255), "cheat": (0, 0, 255)}


def main(exercise="squat", camera_index=0):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Camera not found. Try another camera index or check camera permission.")
        return

    recorder = SessionRecorder(exercise)
    print(f"Recording to {recorder.path}")

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Could not read from camera.")
                break

            h, w = frame.shape[:2]
            results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if results.pose_landmarks:
                lms = results.pose_landmarks.landmark
                mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                recorder.write(lms, knee(lms, "LEFT", w, h), knee(lms, "RIGHT", w, h),
                               lean(lms, w, h))
            else:
                recorder.write(None)

            # Big coloured banner so you always know what label is being saved
            color = LABEL_COLORS[recorder.label]
            cv2.rectangle(frame, (0, 0), (w, 60), color, -1)
            cv2.putText(frame, f"REC  {exercise}  |  label: {recorder.label.upper()}"
                               f"  |  frames: {recorder.frame}",
                        (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
            cv2.putText(frame, "0 idle  1 correct  2 incorrect  3 cheat  Q save",
                        (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow("ReMotion - Recorder", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if chr(key) in LABELS:
                recorder.set_label(chr(key))

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {recorder.frame} frames to {recorder.close()}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "squat")
