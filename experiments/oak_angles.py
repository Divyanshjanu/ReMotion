"""
ReMotion - 2D vs 3D knee angles on the OAK-D Pro.

Left column: the old 2D angles (from the flat image only).
Right column: real 3D angles (image + depth + camera calibration).
Squat while facing the camera and compare: the 3D numbers stay realistic and the
left/right gap stays small, while 2D jumps around.

Run from the ReMotion folder:  python -m experiments.oak_angles
Keys:  C = calibrate lean (stand straight, then press C; fixes a tilted camera)
       Q = quit
"""
import cv2
import mediapipe as mp

from experiments.live_cheat_detector import knee, lean
from vision.angles import symmetry_index
from vision.camera import open_camera
from vision.pose3d import knee_angle_3d, landmarks_3d, trunk_lean_3d, trunk_vector_3d

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
WHITE, GREEN, CYAN, RED = (255, 255, 255), (0, 255, 0), (255, 220, 0), (0, 0, 255)


def fmt(v, unit=" deg"):
    return f"{v:5.1f}{unit}" if v is not None else "   --"


def gap(a, b):
    return symmetry_index(a, b) if a is not None and b is not None else None


def put(img, text, x, y, color, scale=0.6):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main():
    with open_camera("oak", enable_depth=True) as cam, mp_pose.Pose(min_detection_confidence=0.5,
                                                  min_tracking_confidence=0.5) as pose:
        print("Camera intrinsics (fx, fy, cx, cy):", [round(v, 1) for v in cam.intrinsics])
        up = (0.0, -1.0, 0.0)          # assume a level camera until calibrated
        calibrated = False
        pts = {}
        while True:
            rgb, depth = cam.read()
            if rgb is None:
                break
            rgb = rgb.copy()
            h, w = rgb.shape[:2]
            results = pose.process(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))

            if results.pose_landmarks:
                lms = results.pose_landmarks.landmark
                mp_draw.draw_landmarks(rgb, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

                l2, r2 = knee(lms, "LEFT", w, h), knee(lms, "RIGHT", w, h)
                t2 = lean(lms, w, h)
                pts = landmarks_3d(lms, depth, cam.intrinsics)
                l3, r3 = knee_angle_3d(pts, "LEFT"), knee_angle_3d(pts, "RIGHT")
                t3 = trunk_lean_3d(pts, up)

                cv2.rectangle(rgb, (0, 0), (w, 150), (0, 0, 0), -1)
                put(rgb, "          2D (flat)      3D (depth)", 10, 25, WHITE)
                put(rgb, f"L knee   {fmt(l2)}      {fmt(l3)}", 10, 55, GREEN)
                put(rgb, f"R knee   {fmt(r2)}      {fmt(r3)}", 10, 80, GREEN)
                put(rgb, f"L/R gap  {fmt(gap(l2, r2), ' %')}        {fmt(gap(l3, r3), ' %')}", 10, 105, CYAN)
                put(rgb, f"Lean     {fmt(t2)}      {fmt(t3)}", 10, 130, CYAN)
                if not calibrated:
                    put(rgb, "Stand straight and press C to calibrate lean", 10, h - 15, RED)
            else:
                put(rgb, "No person detected - step back so your full body is visible", 10, 30, RED)

            cv2.imshow("ReMotion - 2D vs 3D (OAK-D Pro)", rgb)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                ref = trunk_vector_3d(pts)
                if ref is not None:
                    up, calibrated = tuple(ref), True
                    print("Lean calibrated: your upright posture is now 0 degrees.")
                else:
                    print("Calibration failed: hips and shoulders must be visible.")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
