# Reference-rep judging (physio shows 3 correct reps, ReMotion compares)

IntelliRehabDS: 2577 reps, 30 people. First 3 correct reps of each person and exercise = reference.

## Seen exercises, unseen people

| Method | AUC | 95% interval | Balanced accuracy | Test reps (bad) |
| --- | --- | --- | --- | --- |
| euclid | 0.76 | 0.67-0.84 | 0.75 | 572 (283) |
| dtw | 0.76 | 0.66-0.83 | 0.75 | 572 (283) |
| ce | 0.82 | 0.74-0.89 | 0.77 | 572 (283) |
| supcon | 0.84 | 0.76-0.90 | 0.79 | 572 (283) |

## Unseen exercises (exercise left out of training)

| Method | AUC | 95% interval | Balanced accuracy | Test reps (bad) |
| --- | --- | --- | --- | --- |
| euclid | 0.67 | 0.39-0.79 | 0.65 | 100 (23) |
| dtw | 0.67 | 0.39-0.80 | 0.64 | 100 (23) |
| ce | 0.76 | 0.51-0.84 | 0.59 | 100 (23) |
| supcon | 0.77 | 0.53-0.88 | 0.69 | 100 (23) |

## Our recordings: Squat (people and camera new to the encoder)

Bad = incorrect or cheat. Threshold for supcon fitted on IntelliRehabDS only.

| Method | AUC | 95% interval | Balanced accuracy | Test reps (bad) |
| --- | --- | --- | --- | --- |
| euclid | 0.81 | 0.81-0.96 | - | 72 (47) |
| dtw | 0.83 | 0.83-1.00 | - | 72 (47) |
| supcon | 0.89 | 0.84-1.00 | 0.74 | 72 (47) |

Reps per person: aradhya {'correct': 21, 'incorrect': 16, 'cheat': 16}, mirza {'correct': 10, 'incorrect': 8, 'cheat': 7}

## Limits

- AUC is threshold-free; balanced accuracy depends on one global distance threshold.
- The reference is the person's own first correct reps (done with the physio), so ReMotion checks consistency with that, not an absolute standard.
- IntelliRehabDS uses Kinect; our recordings use MediaPipe on the OAK-D.
- With few people the 95% intervals are wide; treat them as rough.
