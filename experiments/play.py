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
    python -m experiments.play --depth-check               # OAK-D: show distance (1.5-3.0 m is good)
    python -m experiments.play --camera webcam
    python -m experiments.play --headless --patient ravi --exercise arm_raise   # Pi without a screen
Press C once while standing straight (lean calibration).
Headless: no window; every rep and the speed (fps) are printed. Type in the terminal:
Enter = start (countdown, then the lean is calibrated and reps count), q + Enter = quit
(the summary is still saved; Ctrl+C works too).
The camera view with the skeleton is streamed to a browser: http://remotion.local:8080
Press Q or Esc (or close the window) to quit.
"""
import argparse
import os
import time

import cv2
import pygame

from cloud.session import SessionLog
from cloud.upload import save_session
from game.arcade import make_game
from game.game import GameState, draw_game
from game.levels import LevelPlan
from model.coach import make_coach
from therapy.exercises import EXERCISES
from therapy.plan import PlanItem, PlanProgress, load_plan
from vision.body import BodyTracker
from vision.camera import open_camera
from vision.distance import distance_hint, user_distance_m

WINDOW_W, WINDOW_H = 1280, 540
CAM_W = 640


def frame_to_surface(frame, size):
    """OpenCV BGR image -> pygame surface of the given size."""
    rgb = cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2RGB)
    return pygame.image.frombuffer(rgb.tobytes(), size, "RGB")


_game_surface = None


def with_game(frame, arcade, state, angle, now=None):
    """Headless (Pi): camera image and the game side by side, so the browser preview shows the game."""
    global _game_surface
    import numpy as np
    gw, gh = WINDOW_W - CAM_W, WINDOW_H
    if _game_surface is None:
        _game_surface = pygame.Surface((gw, gh))
    arcade.draw(_game_surface, (0, 0, gw, gh), state, angle, time.time() if now is None else now)
    game = cv2.cvtColor(pygame.surfarray.array3d(_game_surface).swapaxes(0, 1), cv2.COLOR_RGB2BGR)
    cam = cv2.resize(frame, (int(frame.shape[1] * gh / frame.shape[0]), gh))
    return np.hstack([cam, game])


def level_plan(item):
    return LevelPlan(start_angle=item.start, goal_angle=item.goal,
                     lower_is_better=item.info.lower_is_better)


def effective_side(item, coach):
    """'left' / 'right' for a one-sided item (the plan's side, else the coach's reference side), else 'both'."""
    side = item.side if item.side in ("left", "right") else getattr(coach, "side", None)
    return side if side in ("left", "right") else "both"


def session_key(item, coach):
    """Logs and goals are kept per exercise AND side, so left and right sessions stay separate."""
    return item.exercise, effective_side(item, coach)


def new_log(item, coach, patient):
    side = effective_side(item, coach)
    return SessionLog(exercise=item.exercise, patient=patient, side=None if side == "both" else side)


def judging_now(started, resting, done):
    """Reps only count after the start countdown, outside rest, and before the plan is finished."""
    return started and not resting and not done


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
         exercise="squat", judge="auto", strictness=1.0, headless=False, delay=5.0,
         depth_check=False, api_url=None, api_key=None):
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
    arcade = make_game(item.info, (WINDOW_W - CAM_W, WINDOW_H))     # action game, or None -> Climb
    state = GameState(plan=level_plan(item), message=arcade.start_message if arcade
                      else f"Do a {item.info.name.lower()} to start climbing!")
    logs = {session_key(item, coach): new_log(item, coach, patient)}
    goals = {session_key(item, coach): item.goal}
    rest_until = 0.0         # time when the rest between sets ends

    if headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"      # pygame without a screen
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("ReMotion - Climb")
    fonts = {"small": pygame.font.SysFont(None, 26), "big": pygame.font.SysFont(None, 40)}
    clock = pygame.time.Clock()
    calibrate_at = None
    started = not headless               # headless: reps only count after Enter + countdown
    preview = keys = None
    if headless:
        from vision.preview import PreviewServer
        from vision.terminal_keys import TerminalKeys
        preview, keys = PreviewServer(), TerminalKeys()
        print(f"Preview: open http://remotion.local:{preview.port} on the laptop or phone")
        print(f"Press Enter to start ({delay:.0f} s countdown, stand straight).  q + Enter = quit")
    speed = {"t0": time.time(), "frames": 0, "judge_ms": []}
    rep_no = 0

    # Stereo depth is only switched on for the distance check; otherwise the OAK-D
    # sends colour frames only (MediaPipe's 3D landmarks are used for all angles).
    with open_camera(camera, enable_depth=depth_check) as cam, BodyTracker() as tracker:
        running = True
        while running:
          try:
            calibrate = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key in (pygame.K_q, pygame.K_ESCAPE)):
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_c:
                    calibrate = True
            if keys:
                key = keys.get()
                if key == "q":
                    running = False
                elif key == "s" and not started and calibrate_at is None:
                    calibrate_at = time.time() + delay
                    print(f"Starting in {delay:.0f} s: go to your place and stand straight.")
            if calibrate_at and time.time() >= calibrate_at:
                calibrate, calibrate_at, started = True, None, True
                print("Go! Reps count now.")

            frame, depth = cam.read()
            if frame is None:
                print("Could not read from camera.")
                break
            frame = frame.copy()
            body = tracker.process(frame)
            if calibrate:
                print("Lean calibrated." if tracker.calibrate(body) else "Calibration failed.")

            if body is not None:
                tracker.draw(frame, body)
                resting = time.time() < rest_until
                done = progress is not None and progress.finished
                if judging_now(started, resting, done):
                    t_judge = time.perf_counter()
                    result = coach.update(body, state.plan.target)
                    if result:
                        speed["judge_ms"].append((time.perf_counter() - t_judge) * 1000)
                else:
                    # countdown or rest: live angle only, and any half-finished rep is dropped,
                    # so movement during the rest cannot end as a rep when the rest is over
                    result = coach.idle(body)
                if result:
                    target_now = state.plan.target
                    state.on_rep(result.label, result.best, result.message)
                    if arcade:
                        arcade.on_rep(result.label, result.best, target_now, time.time())
                    rep_no += 1
                    if headless:
                        best = "-" if result.best is None else f"{result.best:.0f} deg"
                        extra = f"  distance {result.distance:.2f}" if result.distance is not None else ""
                        print(f"Rep {rep_no}: {result.label:9s} best {best} (target {target_now:.0f})"
                              f"{extra}  -> {state.message}")
                    logs[session_key(item, coach)].add_rep(
                        result.label, result.confidence, result.min_left, result.min_right, result.max_trunk,
                        best=result.best, distance=result.distance, part=result.part,
                        best_left=result.best_left, best_right=result.best_right)
                    if progress and result.label == "correct":
                        event = progress.on_correct_rep()
                        if event == "set_done":
                            rest_until = time.time() + item.rest_s
                            state.message = f"Set done! Rest {item.rest_s} s"
                        elif event == "exercise_done":
                            item = progress.item
                            coach = coaches.get(item)
                            state.plan = level_plan(item)
                            arcade = make_game(item.info, (WINDOW_W - CAM_W, WINDOW_H))
                            coach.reset()
                            logs.setdefault(session_key(item, coach), new_log(item, coach, patient))
                            goals[session_key(item, coach)] = item.goal
                            rest_until = time.time() + item.rest_s
                            state.message = f"Next: {item.info.name}. Rest {item.rest_s} s"
                        elif event == "plan_done":
                            state.message = "Plan complete! Great work"
                            state.flash = "level"

                if coach.angle is not None:
                    cv2.putText(frame, f"{item.info.angle} {coach.angle:.0f} deg  (target {state.plan.target:.0f})",
                                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                if depth is not None:
                    hint, ok = distance_hint(user_distance_m(depth, body.image_landmarks))
                    cv2.putText(frame, hint, (frame.shape[1] - 330, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (0, 255, 0) if ok else (0, 0, 255), 2)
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

            speed["frames"] += 1
            if headless:
                if calibrate_at:
                    cv2.putText(frame, f"Stand straight: {calibrate_at - time.time():.0f}", (20, 120),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
                elif not started:
                    cv2.putText(frame, "Press Enter in the terminal to start", (20, 120),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
                cv2.putText(frame, state.message, (20, frame.shape[0] - 70 if progress else frame.shape[0] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                preview.update(with_game(frame, arcade, state, coach.angle) if arcade else frame)
                elapsed = time.time() - speed["t0"]
                if elapsed >= 10:
                    print(f"  speed: {speed['frames'] / elapsed:.1f} fps")
                    speed["t0"], speed["frames"] = time.time(), 0
                continue
            screen.blit(frame_to_surface(frame, (CAM_W, WINDOW_H)), (0, 0))
            if arcade:
                arcade.draw(screen, (CAM_W, 0, WINDOW_W - CAM_W, WINDOW_H), state, coach.angle, time.time())
            else:
                draw_game(screen, state, (CAM_W, 0, WINDOW_W - CAM_W, WINDOW_H), fonts)
            pygame.display.flip()
            clock.tick(30)
          except KeyboardInterrupt:
            running = False

    pygame.quit()
    if preview:
        preview.close()
    print(f"Session: {state.steps} steps, {state.stars} stars, level {state.plan.level}, "
          f"best streak {state.best_streak}")

    if speed["judge_ms"]:
        print(f"Judging a rep (encoder + checks): {sum(speed['judge_ms']) / len(speed['judge_ms']):.1f} ms on average")
    if progress:
        print(progress.status())
    for key, log in logs.items():
        if not log.reps:
            continue
        name = key[0] if key[1] == "both" else f"{key[0]} ({key[1]})"
        summary = log.summary(level=state.plan.level, steps=state.steps, goal_angle=goals[key])
        print(f"{name}: {summary['reps_correct']} correct, {summary['reps_incorrect']} incorrect, "
              f"{summary['reps_form']} form, {summary['reps_cheat']} cheat")
        path, doc_id, upload = save_session(summary, firebase_key, api_url, api_key)
        print(f"Saved {name} summary to {path}" + (f" and Firebase ({doc_id})" if doc_id else ""))
        if upload and upload[0]:
            print(f"  {upload[1]}")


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
    parser.add_argument("--headless", action="store_true",
                        help="no window (Pi without a screen): print reps and speed instead")
    parser.add_argument("--delay", type=float, default=5.0, help="headless: seconds before calibrating")
    parser.add_argument("--api-url", default=os.getenv("REMOTION_API"),
                        help="ReMotion API to upload session summaries to (default: $REMOTION_API); "
                             "offline is fine, the local copy is always saved")
    parser.add_argument("--depth-check", action="store_true",
                        help="OAK-D: turn on stereo depth to show if you stand 1.5-3.0 m away")
    args = parser.parse_args()
    main(goal=args.goal, start=args.start, camera=args.camera, patient=args.patient,
         firebase_key=args.firebase_key, plan=args.plan, exercise=args.exercise,
         judge=args.judge, strictness=args.strictness, headless=args.headless, delay=args.delay,
         depth_check=args.depth_check, api_url=args.api_url, api_key=os.getenv("REMOTION_API_KEY"))
