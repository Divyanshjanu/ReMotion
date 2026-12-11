# Reference-rep judging (physio shows 3 correct reps, ReMotion compares)

(IntelliRehabDS part skipped: --skip-public; saved encoder and threshold used.)

## Our recordings: Arm raise to the side (people and camera new to the encoder)

Bad = incorrect or cheat. Threshold for supcon fitted on IntelliRehabDS only.

| Method | AUC | 95% interval | Balanced accuracy | Test reps (bad) |
| --- | --- | --- | --- | --- |
| euclid | 0.98 | 0.92-1.00 | - | 73 (41) |
| dtw | 0.95 | 0.87-1.00 | - | 73 (41) |
| supcon | 0.92 | 0.86-0.98 | 0.51 | 73 (41) |

Reps per person: aradhya {'correct': 11, 'incorrect': 5, 'cheat': 5}, aseem {'correct': 11, 'incorrect': 5, 'cheat': 6}, divyansh {'correct': 11, 'incorrect': 5, 'cheat': 5}, mirza {'correct': 11, 'incorrect': 5, 'cheat': 5}

## Our recordings: Squat (people and camera new to the encoder)

Bad = incorrect or cheat. Threshold for supcon fitted on IntelliRehabDS only.

| Method | AUC | 95% interval | Balanced accuracy | Test reps (bad) |
| --- | --- | --- | --- | --- |
| euclid | 0.76 | 0.71-0.92 | - | 106 (68) |
| dtw | 0.78 | 0.72-0.97 | - | 106 (68) |
| supcon | 0.78 | 0.70-0.95 | 0.68 | 106 (68) |

Reps per person: aradhya {'correct': 21, 'incorrect': 16, 'cheat': 16}, aseem {'correct': 11, 'incorrect': 6, 'cheat': 5}, divyansh {'correct': 8, 'incorrect': 5, 'cheat': 5}, mirza {'correct': 10, 'incorrect': 8, 'cheat': 7}

## Limits

- AUC is threshold-free; balanced accuracy depends on one global distance threshold.
- The reference is the person's own first correct reps (done with the physio), so ReMotion checks consistency with that, not an absolute standard.
- IntelliRehabDS uses Kinect; our recordings use MediaPipe on the OAK-D.
- With few people the 95% intervals are wide; treat them as rough.
