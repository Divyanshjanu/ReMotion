"""
ReMotion - play the Climb game with your body.

One window: camera + skeleton on the left, the game on the right.
Every squat is judged by the trained 1D-CNN. Good reps climb the mountain;
reaching the depth target earns stars and levels up toward the physio's goal.

At the end, a summary (numbers only, no video) is saved to data/sessions/
for the physiotherapist dashboard:  python -m cloud.dashboard.app

Run from the ReMotion folder:
    python -m experiments.play                    # default goal 90 deg, start 120 deg
    python -m experiments.play --goal 100 --start 130 --patient divyansh
Press Q or Esc (or close the window) to quit.
"""
import argparse

import cv2
import mediapipe as mp
import pygame

from cloud.session import SessionLog
from cloud.upload import save_session
from experiments.live_cheat_detector import knee, lean
from game.game import GameState, draw_game
from game.levels import LevelPlan
from model.predict import RepClassifier, live_features
from vision.angles import robust_high, robust_low

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

WINDOW_W, WINDOW_H = 1280, 540
CAM_W = 640


def frame_to_surface(frame, size):
    """OpenCV BGR image -> pygame surface of the given size."""
    rgb = cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2RGB)
    return pygame.image.frombuffer(rgb.tobytes(), size, "RGB")


def new_rep():
    """Empty per-rep buffers for left knee, right knee and trunk lean."""
    return {"left": [], "right": [], "trunk": []}


def lower(a, b):
    """Smaller of two angles, ignoring missing values."""
    return b if a is None else a if b is None else min(a, b)


def main(goal=90.0, start=120.0, camera_index=0, patient="demo", firebase_key=None):
    coach = RepClassifier()
    state = GameState(plan=LevelPlan(start_angle=start, goal_angle=goal))
    log = SessionLog(exercise="squat", patient=patient)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Camera not found. Try another camera index or check camera permission.")
        return

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("ReMotion - Climb")
    fonts = {"small": pygame.font.SysFont(None, 26), "big": pygame.font.SysFont(None, 40)}
    clock = pygame.time.Clock()
    rep = new_rep()          # every angle seen during the rep in progress

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key in (pygame.K_q, pygame.K_ESCAPE)):
                    running = False

            ok, frame = cap.read()
            if not ok:
                print("Could not read from camera.")
                break

            h, w = frame.shape[:2]
            results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if results.pose_landmarks:
                lms = results.pose_landmarks.landmark
                mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                left, right = knee(lms, "LEFT", w, h), knee(lms, "RIGHT", w, h)
                knees = [a for a in (left, right) if a is not None]
                current = min(knees) if knees else None

                trunk = lean(lms, w, h)
                rep["left"].append(left)
                rep["right"].append(right)
                rep["trunk"].append(trunk)

                result = coach.update(live_features(lms, left, right, trunk), current)
                if result:
                    # Robust values: one glitchy pose frame cannot fake a deep bend
                    min_left, min_right = robust_low(rep["left"]), robust_low(rep["right"])
                    state.on_rep(result[0], lower(min_left, min_right))
                    log.add_rep(result[0], result[1], min_left, min_right, robust_high(rep["trunk"]))
                    rep = new_rep()
                elif current is not None and current >= 160:
                    rep = new_rep()          # standing between reps: start fresh

                if current is not None:
                    cv2.putText(frame, f"Knee {current:.0f} deg  (target {state.plan.target:.0f})",
                                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "Step back so your full body is visible",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

            screen.blit(frame_to_surface(frame, (CAM_W, WINDOW_H)), (0, 0))
            draw_game(screen, state, (CAM_W, 0, WINDOW_W - CAM_W, WINDOW_H), fonts)
            pygame.display.flip()
            clock.tick(30)

    cap.release()
    pygame.quit()
    print(f"Session: {state.steps} steps, {state.stars} stars, level {state.plan.level}, "
          f"best streak {state.best_streak}")
    print("Reps:", coach.summary())

    summary = log.summary(level=state.plan.level, steps=state.steps, goal_angle=goal)
    path, doc_id = save_session(summary, firebase_key)
    print(f"Saved session summary to {path}" + (f" and Firebase ({doc_id})" if doc_id else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ReMotion Climb game")
    parser.add_argument("--goal", type=float, default=90.0, help="physio's goal knee angle")
    parser.add_argument("--start", type=float, default=120.0, help="first, easier target")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--patient", default="demo", help="name shown on the dashboard")
    parser.add_argument("--firebase-key", default=None, help="optional Firebase key file")
    args = parser.parse_args()
    main(goal=args.goal, start=args.start, camera_index=args.camera,
         patient=args.patient, firebase_key=args.firebase_key)
