# Recording day checklist

Setup: Mac + OAK-D Pro (on the Mac: **no** Y-splitter), tripod about 3 m away at hip height,
whole body (head to feet) in the picture, plain background, good light.
Everything runs in the VS Code terminal on the Mac, from the ReMotion folder.
Roles: 1 person exercises, 1 at the laptop (keys), 1 counts reps by hand and holds the goniometer.
About 20 minutes per person.

## 1. Squat (about 6 min)

```bash
python -m experiments.record_session squat --person <name>
```

| Step | Key | What the person does |
| --- | --- | --- |
| Stand straight | C | lean calibration (5 s countdown) |
| Correct | 1 | 8 good squats, slow, to about 90 deg |
| Incorrect | 2 | 5 half squats (only a little bend) |
| Cheat | 3 | 5 squats leaning the chest far forward |
| Correct | 1 | 3 more good squats |
| Done | 0 then Q | type the hand count (all reps, should be 21) |

## 2. Arm raise, left arm (about 6 min)

```bash
python -m experiments.record_session arm_raise --person <name>
```

| Step | Key | What the person does |
| --- | --- | --- |
| Stand straight | C | lean calibration |
| Correct | 1 | 8 raises straight out to the side to shoulder height, slow |
| Incorrect | 2 | 5 half raises (about 50 deg) |
| Cheat | 3 | 5 raises with the elbow bent or the body leaning sideways |
| Correct | 1 | 3 more good raises |
| Done | 0 then Q | type the hand count (should be 21) |

Rest a few seconds with the arm down between reps, so each rep is clearly separate.

## 3. Angle check with a phone level app (about 6 min)

```bash
python -m experiments.angle_check --person <name> --joint knee --side left --tool phone
python -m experiments.angle_check --person <name> --joint shoulder_abduction --side left --tool phone
```

We have no goniometer, so a phone level app is the reference (iPhone: Measure -> Level).
The person keeps the trunk upright and holds each pose; the laptop person presses SPACE;
the phone person lays the phone's long edge along the segment and reads the tilt from
horizontal; the laptop person types it in. The script turns it into the joint angle.

| Joint | Poses (4 each) | Phone readings asked for |
| --- | --- | --- |
| Knee | straight, about 135, about 110, about 90 deg (hold a chair) | thigh tilt, then shin tilt |
| Shoulder abduction | arm about 30, 60, 90, 120 deg out to the side | upper-arm tilt, then "hand above shoulder? y/n" |

Practise once before the first person: standing straight, the thigh and the shin should
both read about 90 deg, which gives a knee angle of about 180.

## 4. After everyone is done

```bash
python -m model.evaluate                          # leave-one-person-out, rule vs 1D-CNN vs LSTM (squat)
python -m model.template_eval --skip-public       # reference judging on our squats and arm raises
python -m experiments.count_check                 # rep counting vs hand count
python -m experiments.angle_check --report        # angle error 3D vs 2D
```

Reports land in docs/. Commit data/raw, data/rep_counts.csv, data/angle_check.csv and docs/.
