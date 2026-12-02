"""
ReMotion - play the Climb game with your body.

One window: camera + skeleton on the left, the game on the right.
Every rep is judged by the coach (model/coach.py):
  - if the physio recorded a reference for this patient and exercise
    (experiments/record_reference.py), each rep is compared with it: form, plus
    the level's target angle. Works for every exercise in therapy/exercises.py.
  - otherwise squats fall back to the 1D-CNN trained on our recordings.
Good reps climb the mountain; reaching the target earns stars and levels up
toward the physio's goal.

At the end, a summary (numbers only, no video) is saved to data/sessions/
for the physiotherapist dashboard:  python -m cloud.dashboard.app

With a physiotherapist's plan (see therapy/plan.py), the game follows it:
exercise by exercise, set by set, with a rest between sets. Only correct reps count.

Run from the ReMotion folder:
    python -m experiments.play --plan ravi                 # follow data/plans/ravi.json
    python -m experiments.play --patient ravi --exercise arm_raise --start 45 --goal 90
    python -m experiments.play --judge cnn                 # force the 1D-CNN (squat)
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
from model.coach import make_coach
from therapy.exercises import EXERCISES
from therapy.plan import PlanItem, PlanProgress, load_plan
from vision.body import BodyTracker
from vision.camera import open_camera

WINDOW_W, WINDOW_H = 1280, 540
CAM_W = 640


def frame_to_surface(frame, size):
    """OpenCV BGR image -> pygame surface of the given size."""
    rgb = cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2RGB)
    return pygame.image.frombuffer(rgb.tobytes(), size, "RGB")


def level_plan(item):
    return LevelPlan(start_angle=item.start, goal_angle=item.goal,
                     lower_is_better=item.info.lower_is_better)


class Coaches:
    """One coach per exercise, created once; the rep encoder is loaded only once."""

    def __init__(self, patient, judge, strictness):
        self.patient, self.judge, self.strictness = patient, judge, strictness
        self.encoder, self.cache = None, {}

    def get(self, item):
        key = (item.exercise, item.side)
        if key not in self.cache:
            coach, reason = make_coach(item.info, self.patient, self.judge, item.side,
                                       self.encoder, self.strictness)
            if coach is not None and coach.kind == "reference":
                self.encoder = coach.judge.encoder
            print(reason)
            self.cache[key] = coach
        return self.cache[key]


def main(goal=None, start=None, camera="oak", patient="demo", firebase_key=None, plan=None,
         exercise="squat", judge="auto", strictness=1.0):
    progress = None
    if plan:
        patient_plan = load_plan(plan)
        patient = patient_plan.patient
    coaches = Coaches(patient, judge, strictness)
    if plan:
        usable = [i for i in patient_plan.ready_items() if coaches.get(i) is not None]
        if not usable:
            print("Nothing in this plan can be judged yet (see the messages above).")
            return
        progress = PlanProgress(usable)
        print(f"Following {patient}'s plan: {progress.status()}")
        item = progress.item
    else:
        info = EXERCISES[exercise]
        item = PlanItem(exercise, start=info.default_start if start is None else start,
                        goal=info.default_goal if goal is None else goal)
        if coaches.get(item) is None:
            return
    coach = coaches.get(item)
    state = GameState(plan=level_plan(item), message=f"Do a {item.info.name.lower()} to start climbing!")
    logs = {item.exercise: SessionLog(exercise=item.exercise, patient=patient)}
    goals = {item.exercise: item.goal}
    rest_until = 0.0         # time when the rest between sets ends

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("ReMotion - Climb")
    fonts = {"small": pygame.font.SysFont(None, 26), "big": pygame.font.SysFont(None, 40)}
    clock = pygame.time.Clock()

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
                result = coach.update(body, state.plan.target)
                resting = time.time() < rest_until
                done = progress is not None and progress.finished
                if result and not resting and not done:
                    state.on_rep(result.label, result.best, result.message)
                    logs[item.exercise].add_rep(result.label, result.confidence, result.min_left,
                                                result.min_right, result.max_trunk, best=result.best,
                                                distance=result.distance, part=result.part)
                    if progress and result.label == "correct":
                        event = progress.on_correct_rep()
                        if event == "set_done":
                            rest_until = time.time() + item.rest_s
                            state.message = f"Set done! Rest {item.rest_s} s"
                        elif event == "exercise_done":
                            item = progress.item
                            coach = coaches.get(item)
                            state.plan = level_plan(item)
                            logs.setdefault(item.exercise,
                                            SessionLog(exercise=item.exercise, patient=patient))
                            goals[item.exercise] = item.goal
                            rest_until = time.time() + item.rest_s
                            state.message = f"Next: {item.info.name}. Rest {item.rest_s} s"
                        elif event == "plan_done":
                            state.message = "Plan complete! Great work"
                            state.flash = "level"

                if coach.angle is not None:
                    cv2.putText(frame, f"{item.info.angle} {coach.angle:.0f} deg  (target {state.plan.target:.0f})",
                                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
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

    if progress:
        print(progress.status())
    for name, log in logs.items():
        if not log.reps:
            continue
        summary = log.summary(level=state.plan.level, steps=state.steps, goal_angle=goals[name])
        print(f"{name}: {summary['reps_correct']} correct, {summary['reps_incorrect']} incorrect, "
              f"{summary['reps_form']} form, {summary['reps_cheat']} cheat")
        path, doc_id = save_session(summary, firebase_key)
        print(f"Saved {name} summary to {path}" + (f" and Firebase ({doc_id})" if doc_id else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ReMotion Climb game")
    parser.add_argument("--exercise", choices=list(EXERCISES), default="squat",
                        help="free play exercise (ignored with --plan)")
    parser.add_argument("--goal", type=float, default=None, help="physio's goal angle")
    parser.add_argument("--start", type=float, default=None, help="first, easier target")
    parser.add_argument("--camera", choices=["oak", "webcam"], default="oak")
    parser.add_argument("--patient", default="demo", help="name shown on the dashboard")
    parser.add_argument("--firebase-key", default=None, help="optional Firebase key file")
    parser.add_argument("--plan", default=None, help="patient name or plan file from therapy.plan")
    parser.add_argument("--judge", choices=["auto", "reference", "cnn"], default="auto",
                        help="auto: physio reference if recorded, else the 1D-CNN (squat)")
    parser.add_argument("--strictness", type=float, default=1.0,
                        help="above 1 = stricter form check, below 1 = more forgiving")
    args = parser.parse_args()
    main(goal=args.goal, start=args.start, camera=args.camera, patient=args.patient,
         firebase_key=args.firebase_key, plan=args.plan, exercise=args.exercise,
         judge=args.judge, strictness=args.strictness)
