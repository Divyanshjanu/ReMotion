"""
ReMotion - angle check: ReMotion's angle vs a goniometer (the physio's tool).

The person holds a pose (for example the knee bent, or the arm out to the side);
a teammate measures the same joint with a goniometer (or a phone angle app).
ReMotion averages the angle over 1 second, two ways:
    3D   MediaPipe world landmarks (what ReMotion uses)
    2D   the same landmarks on the flat camera image (what a normal webcam app does)
Each measurement is saved to data/angle_check.csv; --report gives the error.

Keys (in the camera window): SPACE = measure now, Q = quit.

From the ReMotion folder:
    python -m experiments.angle_check --person mirza --joint knee --side left
    python -m experiments.angle_check --person mirza --joint shoulder_abduction --side left
    python -m experiments.angle_check --report
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from vision.exercise_angles import hip_abduction, shoulder_abduction
from vision.pose3d import knee_angle_3d, world_points

CHECK_FILE = Path("data/angle_check.csv")
JOINTS = ("knee", "shoulder_abduction", "hip_abduction")
FIELDS = ["person", "joint", "side", "goniometer", "angle_3d", "angle_2d", "std_3d", "frames"]


def joint_value(points, joint, side):
    """Angle of one joint from points (2D or 3D), or None."""
    if joint == "knee":
        return knee_angle_3d(points, side.upper())
    if joint == "shoulder_abduction":
        return shoulder_abduction(points, side)
    return hip_abduction(points, side)


def image_points(landmarks, width, height, min_visibility=0.5):
    """Normalised image landmarks -> {index: (x, y) in pixels}, so x and y use the same unit."""
    if landmarks is None:
        return {}
    return {i: np.array([lm.x * width, lm.y * height])
            for i, lm in enumerate(landmarks.landmark) if lm.visibility >= min_visibility}


def save_row(row, path=CHECK_FILE):
    path = Path(path)
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def report(path=CHECK_FILE):
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f)]
    lines = ["# Angle check: ReMotion vs goniometer", "",
             "Error = ReMotion - goniometer. MAE = mean absolute error. "
             "95% limits = mean error +/- 1.96 x SD (Bland-Altman).", "",
             "| Joint | Method | Poses | MAE (deg) | Mean error | 95% limits |", "| --- | --- | --- | --- | --- | --- |"]
    for joint in JOINTS:
        sel = [r for r in rows if r["joint"] == joint]
        if not sel:
            continue
        truth = np.array([float(r["goniometer"]) for r in sel])
        for method in ("3d", "2d"):
            vals = np.array([float(r[f"angle_{method}"]) if r[f"angle_{method}"] else np.nan for r in sel])
            ok = ~np.isnan(vals)
            err = vals[ok] - truth[ok]
            if len(err) == 0:
                continue
            sd = err.std(ddof=1) if len(err) > 1 else 0.0
            lines.append(f"| {joint} | {method.upper()} | {len(err)} | {np.abs(err).mean():.1f} | "
                         f"{err.mean():+.1f} | {err.mean() - 1.96 * sd:+.1f} to {err.mean() + 1.96 * sd:+.1f} |")
    lines += ["", f"People: {', '.join(sorted({r['person'] for r in rows}))}. "
                  "A goniometer itself is only accurate to a few degrees."]
    return "\n".join(lines) + "\n"


def main(person, joint, side, camera="oak", frames=30):
    import cv2
    from vision.body import BodyTracker
    from vision.camera import open_camera
    measuring, buf3, buf2 = 0, [], []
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
            a3 = a2 = None
            if body is not None:
                a3 = joint_value(world_points(body.results.pose_world_landmarks), joint, side)
                a2 = joint_value(image_points(body.results.pose_landmarks, w, h), joint, side)
            if measuring:
                if a3 is not None:
                    buf3.append(a3)
                if a2 is not None:
                    buf2.append(a2)
                measuring -= 1
                if measuring == 0:
                    if not buf3:
                        print("Joint not visible, try again.")
                    else:
                        m3, m2 = float(np.mean(buf3)), (float(np.mean(buf2)) if buf2 else None)
                        print(f"ReMotion: 3D {m3:.1f} deg, 2D {m2 if m2 is None else round(m2, 1)} deg "
                              f"(spread {np.std(buf3):.1f})")
                        answer = input("Goniometer reading in degrees (Enter = throw away): ").strip()
                        try:
                            save_row({"person": person, "joint": joint, "side": side,
                                      "goniometer": float(answer), "angle_3d": round(m3, 1),
                                      "angle_2d": "" if m2 is None else round(m2, 1),
                                      "std_3d": round(float(np.std(buf3)), 2), "frames": len(buf3)})
                            print(f"Saved to {CHECK_FILE}. Next pose: SPACE, or Q to quit.")
                        except ValueError:
                            print("Not saved.")
            text = f"{joint} {side}: 3D {a3:.0f}" if a3 is not None else f"{joint} {side}: not visible"
            if a2 is not None:
                text += f" | 2D {a2:.0f}"
            cv2.rectangle(frame, (0, 0), (w, 60), (0, 200, 255) if measuring else (60, 60, 60), -1)
            cv2.putText(frame, ("HOLD STILL... " if measuring else "") + text, (20, 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(frame, "SPACE measure   Q quit", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)
            cv2.imshow("ReMotion - Angle check", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and not measuring:
                measuring, buf3, buf2 = frames, [], []
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--person")
    parser.add_argument("--joint", choices=JOINTS, default="knee")
    parser.add_argument("--side", choices=["left", "right"], default="left")
    parser.add_argument("--camera", choices=["oak", "webcam"], default="oak")
    parser.add_argument("--report", action="store_true", help="only print the error report")
    args = parser.parse_args()
    if args.report:
        text = report()
        Path("docs/angle_check.md").write_text(text)
        print(text + "\nSaved docs/angle_check.md")
    else:
        if not args.person:
            parser.error("--person is needed to measure")
        main(args.person, args.joint, args.side, args.camera)
