"""
ReMotion - live cheat detector demo (webcam).

Shows knee angles, left vs right symmetry, trunk lean, and counts reps as
GOOD or CHEAT. A rep is a CHEAT if the trunk tilts more than the limit during it.

Note: with a webcam facing you, trunk lean measures SIDEWAYS tilt.
Forward lean (towards the camera) needs depth, which the OAK-D Pro will add.

Run from the ReMotion folder:  python -m experiments.live_cheat_detector
Press Q to quit.
"""
import cv2
import mediapipe as mp

from vision.angles import joint_angle, symmetry_index, trunk_lean
from vision.cheat_detector import RepTracker

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
L = mp_pose.PoseLandmark

MIN_VISIBILITY = 0.6
GREEN, RED, ORANGE, WHITE = (0, 255, 0), (0, 0, 255), (0, 200, 255), (255, 255, 255)


def visible(lms, *ids):
    """True only if every joint in ids is clearly visible."""
    return all(lms[i].visibility >= MIN_VISIBILITY for i in ids)


def px(lms, idx, w, h):
    """Landmark -> pixel (x, y)."""
    return (lms[idx].x * w, lms[idx].y * h)


def knee(lms, side, w, h):
    """Knee angle for 'LEFT' or 'RIGHT', or None if that leg is not visible."""
    hip, kn, ank = (getattr(L, f"{side}_{j}") for j in ("HIP", "KNEE", "ANKLE"))
    if not visible(lms, hip, kn, ank):
        return None
    return joint_angle(px(lms, hip, w, h), px(lms, kn, w, h), px(lms, ank, w, h))


def lean(lms, w, h):
    """Trunk tilt from vertical in degrees, or None if hips/shoulders are not visible."""
    ids = (L.LEFT_HIP, L.RIGHT_HIP, L.LEFT_SHOULDER, L.RIGHT_SHOULDER)
    if not visible(lms, *ids):
        return None
    return trunk_lean(*(px(lms, i, w, h) for i in ids))


def show(frame, text, y, color, scale=0.8):
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def fmt(value, unit=" deg"):
    return f"{value:5.1f}{unit}" if value is not None else "not visible"


def main(camera_index=0):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Camera not found. Try main(1) or check camera permission.")
        return

    tracker = RepTracker()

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

                tracker.update(min(knees) if knees else None, trunk)

                show(frame, f"Left knee:  {fmt(left)}", 40, GREEN if left else RED)
                show(frame, f"Right knee: {fmt(right)}", 75, GREEN if right else RED)
                if left is not None and right is not None:
                    show(frame, f"Symmetry gap: {symmetry_index(left, right):4.1f} %", 110, WHITE)
                show(frame, f"Trunk lean: {fmt(trunk)}", 145,
                     RED if tracker.is_leaning(trunk) else GREEN)
                show(frame, f"Good: {tracker.good_reps}   Cheat: {tracker.cheat_reps}   "
                            f"Stage: {tracker.stage}", 185, ORANGE, 0.9)

                if tracker.is_leaning(trunk) and tracker.stage == "down":
                    show(frame, "Don't lean! Keep your back straight", 230, RED, 0.9)
                elif tracker.last_result:
                    color = GREEN if tracker.last_result == "good" else RED
                    show(frame, f"Last rep: {tracker.last_result.upper()}", 230, color, 0.9)
                if not knees:
                    show(frame, "Step back so your full body is visible", 270, RED, 0.6)

            cv2.imshow("ReMotion - Cheat Detector", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Session summary:", tracker.history)


if __name__ == "__main__":
    main()
