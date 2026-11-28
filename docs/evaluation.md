# Knee angle methods: 2D vs 3D evaluation

**Date:** 2026-11-27
**Camera:** OAK-D Pro, 1280x800, subpixel stereo depth, IR dots on
**Subject:** 1 person, about 10 slow bodyweight squats per recording, lean calibrated while standing
**Distance:** about 3.5–4 m (limited by the room; no tripod)

## Methods compared

| Method | How the knee angle is computed |
| --- | --- |
| 2D | MediaPipe keypoints in the flat image |
| 3D depth | 2D keypoints + OAK-D depth sampled at each joint, deprojected with camera intrinsics |
| 3D depth sm. | 3D depth with a 5-frame rolling median |
| MP world 3D | MediaPipe's learned 3D pose estimate (world landmarks) |

## Results: facing the camera (377 frames)

| Metric | 2D | 3D depth | 3D depth sm. | MP world 3D |
| --- | --- | --- | --- | --- |
| Avg L/R gap in squat (%) | 14.0 | 44.0 | 42.7 | **7.2** |
| Impossible angles (%) | 4.4 | 13.7 | 13.0 | **0.0** |
| Avg frame-to-frame jump (deg) | 7.47 | 11.42 | 8.66 | **5.89** |
| Deepest knee, 5th percentile (deg) | 34.2 | 6.5 | 7.6 | **56.4** |

## Results: body turned 45 degrees (308 frames)

| Metric | 2D | 3D depth | 3D depth sm. | MP world 3D |
| --- | --- | --- | --- | --- |
| Avg L/R gap in squat (%) | 13.0 | 41.9 | 39.1 | 16.6 |
| Impossible angles (%) | 11.5 | 13.8 | 11.1 | 9.9 |
| Avg frame-to-frame jump (deg) | 9.93 | 11.34 | 8.97 | 9.28 |
| Deepest knee, 5th percentile (deg) | 29.6 | 14.4 | 16.7 | 26.6 |

## Findings

1. **MP world 3D is the best method when facing the camera.** It has the smallest
   left/right gap, no impossible angles, the least jitter, and a realistic deepest squat.
2. **Sampling depth at 2D keypoints fails in squats.** When squatting towards the
   camera, the hips are hidden behind the thighs. The depth camera measures the closest
   surface (the front of the thigh), not the hip joint, so the 3D hip is pulled towards
   the camera and knee angles collapse (as low as 6.5 degrees). Smoothing does not fix a
   systematic error. Depth measures surfaces, not joints.
3. **A 45-degree view is worse for every method,** because the near leg hides the far
   leg. ReMotion compares both legs, so a front-facing camera is the right choice.
4. Standing still, 2D was the steadiest method; the problems only appear in the squat.

## Decision

- Camera placement: front-facing.
- Knee angles, symmetry and lean: MediaPipe world 3D.
- OAK-D Pro roles: on-device AI, dark room mode (IR), and user distance checks.

## Limitations

- One subject, and about 3.5–4 m distance because of room size and no tripod.
  Repeating at 2–2.5 m with a fixed stand is planned.
- No ground truth (for example a goniometer) yet, so "realistic" is judged against
  typical squat ranges. Goniometer comparison is planned.

Raw data: `data/raw/compare_20261127_192059.csv` (front) and
`data/raw/compare_20261127_192352.csv` (45 degrees).
