"""
ReMotion - Live pose demo (webcam).
Shows the skeleton, live knee angles and a squat rep counter.
An angle is shown only when the hip, knee and ankle are really visible.
Press Q to quit.
"""
import cv2
import numpy as np
import mediapipe as mp

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
L = mp_pose.PoseLandmark

# Rep rules (degrees). Knee angle is ~170-180 when standing, smaller when you bend.
DOWN_ANGLE = 100   # below this = "down" (squat)
UP_ANGLE = 160     # above this = "up" (standing again) -> 1 rep

# A joint counts as visible only if MediaPipe is at least this sure (0 to 1).
MIN_VISIBILITY = 0.6

GREEN, RED, ORANGE = (0, 255, 0), (0, 0, 255), (0, 200, 255)


def joint_angle(a, b, c):
    """Angle at point b (in degrees) formed by points a-b-c."""
    a, b, c = np.array(a, float), np.array(b, float), np.array(c, float)
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def is_visible(landmarks, *ids):
    """True only if every joint in ids is clearly visible."""
    return all(landmarks[i].visibility >= MIN_VISIBILITY for i in ids)


def pixel(landmarks, idx, w, h):
    """Landmark -> pixel (x, y). Pixels keep the angle correct for any screen shape."""
    lm = landmarks[idx]
    return (lm.x * w, lm.y * h)


def knee_angle(landmarks, side, w, h):
    """Knee angle for 'LEFT' or 'RIGHT', or None if that leg is not visible."""
    hip, knee, ankle = (getattr(L, f"{side}_{j}") for j in ("HIP", "KNEE", "ANKLE"))
    if not is_visible(landmarks, hip, knee, ankle):
        return None
    return joint_angle(pixel(landmarks, hip, w, h),
                       pixel(landmarks, knee, w, h),
                       pixel(landmarks, ankle, w, h))


def show(frame, text, y, color, scale=0.8):
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main(camera_index=0):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Camera not found. Try main(1) or check camera permission.")
        return

    reps, stage = 0, "up"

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

                left = knee_angle(lms, "LEFT", w, h)
                right = knee_angle(lms, "RIGHT", w, h)

                show(frame, f"Left knee:  {left:5.1f} deg" if left is not None
                     else "Left knee:  not visible", 40, GREEN if left is not None else RED)
                show(frame, f"Right knee: {right:5.1f} deg" if right is not None
                     else "Right knee: not visible", 75, GREEN if right is not None else RED)

                visible = [a for a in (left, right) if a is not None]
                if visible:
                    knee = min(visible)          # use the more bent knee
                    if knee < DOWN_ANGLE:
                        stage = "down"
                    if knee > UP_ANGLE and stage == "down":
                        stage = "up"
                        reps += 1
                else:
                    show(frame, "Step back so your full body (head to feet) is visible",
                         150, RED, 0.6)

                show(frame, f"Reps: {reps}   Stage: {stage}", 115, ORANGE, 0.9)

            cv2.imshow("ReMotion - Live Pose", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
