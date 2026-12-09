"""
ReMotion - record 2D vs 3D knee angles for a report-ready comparison.

Every frame saves the knee angles from four methods (plus lean) to
data/raw/compare_<date>.csv. When you press Q, it prints a statistics table.
  2D            - flat image only
  3D depth      - 2D keypoints + OAK-D depth at each joint
  3D depth sm.  - the same, smoothed over 5 frames
  MP world 3D   - MediaPipe's own learned 3D estimate (handles hidden joints)

How to use:
  1. Stand straight, click the window, press C once (lean calibration).
  2. Do about 10 slow squats facing the camera, arms out in front.
  3. Press Q.

Run from the ReMotion folder:
    python -m experiments.compare_2d_3d            # 640x400, fast
    python -m experiments.compare_2d_3d --hires    # 1280x800, more pixels per joint
"""
import argparse
import csv
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp

from experiments.live_cheat_detector import knee, lean
from vision.camera import OakSource
from vision.compare_stats import format_table, summarize
from vision.pose3d import (knee_angle_3d, landmarks_3d, trunk_lean_3d, trunk_vector_3d,
                           world_points)
from vision.smoothing import RollingMedian

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
COLUMNS = ["frame", "l2", "r2", "t2", "l3", "r3", "t3", "l3s", "r3s", "t3s", "lw", "rw"]


def r1(v):
    return None if v is None else round(v, 1)


def main(hires=False):
    size = (1280, 800) if hires else (640, 400)
    rows = []
    smooth = RollingMedian(window=5)
    up, calibrated, pts = (0.0, -1.0, 0.0), False, {}

    with OakSource(size=size, enable_depth=True) as cam, mp_pose.Pose(min_detection_confidence=0.5,
                                                    min_tracking_confidence=0.5) as pose:
        while True:
            rgb, depth = cam.read()
            if rgb is None:
                break
            rgb = rgb.copy()
            h, w = rgb.shape[:2]
            res = pose.process(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
            if res.pose_landmarks:
                lms = res.pose_landmarks.landmark
                mp_draw.draw_landmarks(rgb, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                pts = landmarks_3d(lms, depth, cam.intrinsics)
                row = {"frame": len(rows),
                       "l2": knee(lms, "LEFT", w, h), "r2": knee(lms, "RIGHT", w, h),
                       "t2": lean(lms, w, h),
                       "l3": knee_angle_3d(pts, "LEFT"), "r3": knee_angle_3d(pts, "RIGHT"),
                       "t3": trunk_lean_3d(pts, up)}
                world = world_points(res.pose_world_landmarks)
                row["lw"], row["rw"] = knee_angle_3d(world, "LEFT"), knee_angle_3d(world, "RIGHT")
                row["l3s"] = smooth.update("l", row["l3"])
                row["r3s"] = smooth.update("r", row["r3"])
                row["t3s"] = smooth.update("t", row["t3"])
                if calibrated:
                    rows.append(row)
                    msg = f"Recording: {len(rows)} frames   3D knees {r1(row['l3s'])} / {r1(row['r3s'])}"
                    color = (0, 255, 0)
                else:
                    msg, color = "Stand straight and press C to start recording", (0, 0, 255)
                cv2.putText(rgb, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * w / 640, color, 2)

            cv2.imshow("ReMotion - 2D vs 3D recorder", rgb)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                ref = trunk_vector_3d(pts)
                if ref is not None:
                    up, calibrated = tuple(ref), True
                    print("Calibrated. Recording started - do about 10 slow squats, then press Q.")
                else:
                    print("Calibration failed: hips and shoulders must be visible.")
    cv2.destroyAllWindows()

    if not rows:
        print("Nothing recorded (press C to start recording).")
        return
    out = Path("data/raw") / f"compare_{datetime.now():%Y%m%d_%H%M%S}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: r1(v) if k != "frame" else v for k, v in row.items()})
    print(f"\nSaved {len(rows)} frames to {out}\n")
    print(format_table(summarize(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hires", action="store_true", help="use 1280x800 instead of 640x400")
    main(hires=parser.parse_args().hires)
