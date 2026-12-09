"""
ReMotion - angle check: ReMotion's angle vs a goniometer (the physio's tool).

The person holds a pose (for example the knee bent, or the arm out to the side);
a teammate measures the same joint with a goniometer (or a phone angle app).
ReMotion averages the angle over 1 second, two ways:
    3D   MediaPipe world landmarks (what ReMotion uses)
    2D   the same landmarks on the flat camera image (what a normal webcam app does)
Each measurement is saved to data/angle_check.csv; --report gives the error.

Keys (in the camera window): SPACE = measure now, Q = quit.

No goniometer? Use --tool phone with a level / inclinometer app (iPhone: Measure -> Level).
Lay the phone's long edge along the body segment and read its tilt from horizontal:
    knee                 two readings: thigh, then shin (knee = 180 - thigh tilt - shin tilt,
                         both measured from vertical)
    shoulder_abduction   upper arm, plus whether the hand is above shoulder height
    hip_abduction        thigh (the foot is always below the hip)
The script turns the readings into the joint angle; the person keeps the trunk upright.

From the ReMotion folder:
    python -m experiments.angle_check --person mirza --joint knee --side left
    python -m experiments.angle_check --person mirza --joint shoulder_abduction --side left
    python -m experiments.angle_check --person mirza --joint knee --side left --tool phone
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
TOOLS = ("goniometer", "phone")
# "goniometer" holds the reference angle, whichever tool measured it ("tool" says which)
FIELDS = ["person", "joint", "side", "goniometer", "angle_3d", "angle_2d", "std_3d", "frames", "tool"]


def knee_from_phone(thigh_tilt, shin_tilt):
    """Knee angle (180 = straight) from the phone's tilt from horizontal on the thigh and on the shin.
    Tilt from vertical = 90 - tilt from horizontal; the bend at the knee is the sum of both."""
    for t in (thigh_tilt, shin_tilt):
        if not 0 <= t <= 90:
            raise ValueError("a tilt from horizontal is between 0 and 90 degrees")
    return 180.0 - (90.0 - thigh_tilt) - (90.0 - shin_tilt)


def abduction_from_phone(tilt, above_horizontal=False):
    """Abduction (0 = segment straight down) from the tilt from horizontal of the upper arm or thigh."""
    if not 0 <= tilt <= 90:
        raise ValueError("a tilt from horizontal is between 0 and 90 degrees")
    return 90.0 + tilt if above_horizontal else 90.0 - tilt


def ask_reference(joint, tool, ask=input):
    """Ask for the reference reading(s); returns the angle in degrees, or None to throw the pose away."""
    try:
        if tool == "goniometer":
            answer = ask("Goniometer reading in degrees (Enter = throw away): ").strip()
            return float(answer) if answer else None
        if joint == "knee":
            thigh = ask("Phone on the THIGH, tilt from horizontal (Enter = throw away): ").strip()
            if not thigh:
                return None
            shin = ask("Phone on the SHIN, tilt from horizontal: ").strip()
            return knee_from_phone(float(thigh), float(shin))
        segment = "UPPER ARM" if joint == "shoulder_abduction" else "THIGH"
        tilt = ask(f"Phone on the {segment}, tilt from horizontal (Enter = throw away): ").strip()
        if not tilt:
            return None
        above = joint == "shoulder_abduction" and ask("Hand above shoulder height? (y/n): ").strip().lower().startswith("y")
        return abduction_from_phone(float(tilt), above)
    except ValueError as e:
        print(f"Not understood ({e}).")
        return None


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
    lines = ["# Angle check: ReMotion vs a reference tool", "",
             "Reference tools used: " + ", ".join(sorted({r.get("tool") or "goniometer" for r in rows})) + ". "
             "Error = ReMotion - reference. MAE = mean absolute error. "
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
                  "A goniometer or a phone level is itself only accurate to a few degrees."]
    return "\n".join(lines) + "\n"


def main(person, joint, side, camera="oak", frames=30, tool="goniometer"):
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
                        reference = ask_reference(joint, tool)
                        if reference is None:
                            print("Not saved.")
                        else:
                            save_row({"person": person, "joint": joint, "side": side,
                                      "goniometer": round(reference, 1), "angle_3d": round(m3, 1),
                                      "angle_2d": "" if m2 is None else round(m2, 1),
                                      "std_3d": round(float(np.std(buf3)), 2), "frames": len(buf3),
                                      "tool": tool})
                            print(f"Reference {reference:.1f} deg saved to {CHECK_FILE}. "
                                  "Next pose: SPACE, or Q to quit.")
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
    parser.add_argument("--tool", choices=TOOLS, default="goniometer",
                        help="phone = a level app on the body segment instead of a goniometer")
    parser.add_argument("--report", action="store_true", help="only print the error report")
    args = parser.parse_args()
    if args.report:
        text = report()
        Path("docs/angle_check.md").write_text(text)
        print(text + "\nSaved docs/angle_check.md")
    else:
        if not args.person:
            parser.error("--person is needed to measure")
        main(args.person, args.joint, args.side, args.camera, tool=args.tool)
