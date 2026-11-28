"""
ReMotion - how fast does MediaPipe pose run on this machine?

Measures frames per second for each MediaPipe pose model size
(0 = lite, 1 = full, 2 = heavy) with live camera frames, and how often a body
was found. No window is opened, so it also works over SSH on the Raspberry Pi.

Stand in front of the camera while it runs. From the ReMotion folder:
    python -m experiments.pose_speed
    python -m experiments.pose_speed --sizes 0 1 --seconds 10 --camera webcam
"""
import argparse
import time

import mediapipe as mp

from vision.camera import open_camera


def measure(size, camera, seconds):
    """Return (fps, percent of frames with a body) for one model size."""
    pose = mp.solutions.pose.Pose(model_complexity=size)
    try:
        pose.process(open_blank())            # load the model before timing starts
        with open_camera(camera) as cam:
            start, frames, found = time.time(), 0, 0
            while time.time() - start < seconds:
                rgb, _ = cam.read()
                if rgb is None:
                    continue
                result = pose.process(rgb[:, :, ::-1].copy())   # BGR -> RGB
                frames += 1
                found += result.pose_world_landmarks is not None
    finally:
        pose.close()
    return frames / seconds, 100 * found / max(frames, 1)


def open_blank():
    import numpy as np
    return np.zeros((400, 640, 3), dtype=np.uint8)


def main(sizes=(0, 1), camera="oak", seconds=8):
    for size in sizes:
        fps, found = measure(size, camera, seconds)
        print(f"model {size} | {fps:5.1f} fps | body found in {found:3.0f}% of frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--camera", choices=["oak", "webcam"], default="oak")
    parser.add_argument("--seconds", type=float, default=8)
    args = parser.parse_args()
    main(args.sizes, args.camera, args.seconds)
