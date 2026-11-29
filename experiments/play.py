"""
ReMotion - play the Climb game with your body.

One window: camera + skeleton on the left, the game on the right.
Every squat is judged by the trained 1D-CNN. Good reps climb the mountain;
reaching the depth target earns stars and levels up toward the physio's goal.

At the end, a summary (numbers only, no video) is saved to data/sessions/
for the physiotherapist dashboard:  python -m cloud.dashboard.app

With a physiotherapist's plan (see therapy/plan.py), the game follows it:
exercise by exercise, set by set, with a rest between sets. Only correct reps count.

Run from the ReMotion folder:
    python -m experiments.play --plan ravi        # follow data/plans/ravi.json
    python -m experiments.play                    # free play: goal 90 deg, start 120 deg
    python -m experiments.play --goal 100 --start 130 --patient divyansh
    python -m experiments.play --camera webcam
Press C once while standing straight (lean calibration).
Press Q or Esc (or close the window) to quit.
"""
import argparse
import time

import cv2
import pygame

from cloud.session import SessionLog
from cloud.upload import save_session
from game.game import GameState, draw_game
from game.levels import LevelPlan
from model.predict import RepClassifier, live_features
from therapy.plan import PlanItem, PlanProgress, load_plan
from vision.angles import robust_high, robust_low
from vision.body import BodyTracker
from vision.camera import open_camera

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


def main(goal=90.0, start=120.0, camera="oak", patient="demo", firebase_key=None, plan=None):
    coach = RepClassifier()
    progress = None
    if plan:
        patient_plan = load_plan(plan)
        patient = patient_plan.patient
        for item in patient_plan.items:
            if not item.info.ready:
                print(f"Skipping {item.info.name}: not available yet (needs recordings + model).")
        progress = PlanProgress(patient_plan.ready_items())
        print(f"Following {patient}'s plan: {progress.status()}")
    else:
        progress = None
    item = progress.item if progress else PlanItem("squat", start=start, goal=goal)
    state = GameState(plan=LevelPlan(start_angle=item.start, goal_angle=item.goal))
    logs = {item.exercise: SessionLog(exercise=item.exercise, patient=patient)}
    goals = {item.exercise: item.goal}
    rest_until = 0.0         # time when the rest between sets ends

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("ReMotion - Climb")
    fonts = {"small": pygame.font.SysFont(None, 26), "big": pygame.font.SysFont(None, 40)}
    clock = pygame.time.Clock()
    rep = new_rep()          # every angle seen during the rep in progress

    with open_camera(camera) as cam, BodyTracker() as tracker:
        running = True
        while running:
            calibrate = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key in (pygame.K_q, pygame.K_ESCAPE)):
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_c:
                    calibrate = True

            frame, _ = cam.read()
            if frame is None:
                print("Could not read from camera.")
                break
            frame = frame.copy()
            body = tracker.process(frame)
            if calibrate:
                print("Lean calibrated." if tracker.calibrate(body) else "Calibration failed.")

            if body is not None:
                tracker.draw(frame, body)
                current = body.knee
                rep["left"].append(body.left_knee)
                rep["right"].append(body.right_knee)
                rep["trunk"].append(body.trunk_lean)

                result = coach.update(live_features(body.world_landmarks, body.left_knee,
                                                    body.right_knee, body.trunk_lean), current)
                resting = time.time() < rest_until
                done = progress is not None and progress.finished
                if result and not resting and not done:
                    # Robust values: one glitchy pose frame cannot fake a deep bend
                    min_left, min_right = robust_low(rep["left"]), robust_low(rep["right"])
                    state.on_rep(result[0], lower(min_left, min_right))
                    logs[item.exercise].add_rep(result[0], result[1], min_left, min_right,
                                                robust_high(rep["trunk"]))
                    if progress and result[0] == "correct":
                        event = progress.on_correct_rep()
                        if event == "set_done":
                            rest_until = time.time() + item.rest_s
                            state.message = f"Set done! Rest {item.rest_s} s"
                        elif event == "exercise_done":
                            item = progress.item
                            state.plan = LevelPlan(start_angle=item.start, goal_angle=item.goal)
                            logs.setdefault(item.exercise,
                                            SessionLog(exercise=item.exercise, patient=patient))
                            goals[item.exercise] = item.goal
                            rest_until = time.time() + item.rest_s
                            state.message = f"Next: {item.info.name}. Rest {item.rest_s} s"
                        elif event == "plan_done":
                            state.message = "Plan complete! Great work"
                            state.flash = "level"
                    rep = new_rep()
                elif result:
                    rep = new_rep()
                elif current is not None and current >= 160:
                    rep = new_rep()          # standing between reps: start fresh

                if current is not None:
                    cv2.putText(frame, f"Knee {current:.0f} deg  (target {state.plan.target:.0f})",
                                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                if not tracker.calibrated:
                    cv2.putText(frame, "Stand straight and press C", (20, 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                if progress:
                    left = rest_until - time.time()
                    status = f"REST {left:.0f} s" if left > 0 else progress.status()
                    # Bottom of the camera image (its own height, not the window's)
                    cv2.rectangle(frame, (0, frame.shape[0] - 50), (frame.shape[1], frame.shape[0]),
                                  (0, 0, 0), -1)
                    cv2.putText(frame, status, (15, frame.shape[0] - 17),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            else:
                cv2.putText(frame, "Step back so your full body is visible",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

            screen.blit(frame_to_surface(frame, (CAM_W, WINDOW_H)), (0, 0))
            draw_game(screen, state, (CAM_W, 0, WINDOW_W - CAM_W, WINDOW_H), fonts)
            pygame.display.flip()
            clock.tick(30)

    pygame.quit()
    print(f"Session: {state.steps} steps, {state.stars} stars, level {state.plan.level}, "
          f"best streak {state.best_streak}")
    print("Reps:", coach.summary())

    if progress:
        print(progress.status())
    for exercise, log in logs.items():
        if not log.reps:
            continue
        summary = log.summary(level=state.plan.level, steps=state.steps, goal_angle=goals[exercise])
        path, doc_id = save_session(summary, firebase_key)
        print(f"Saved {exercise} summary to {path}" + (f" and Firebase ({doc_id})" if doc_id else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ReMotion Climb game")
    parser.add_argument("--goal", type=float, default=90.0, help="physio's goal knee angle")
    parser.add_argument("--start", type=float, default=120.0, help="first, easier target")
    parser.add_argument("--camera", choices=["oak", "webcam"], default="oak")
    parser.add_argument("--patient", default="demo", help="name shown on the dashboard")
    parser.add_argument("--firebase-key", default=None, help="optional Firebase key file")
    parser.add_argument("--plan", default=None, help="patient name or plan file from therapy.plan")
    args = parser.parse_args()
    main(goal=args.goal, start=args.start, camera=args.camera,
         patient=args.patient, firebase_key=args.firebase_key, plan=args.plan)
