# Leave-one-person-out evaluation

People: aradhya (2 recording(s)), aseem (1 recording(s)), divyansh (1 recording(s)), mirza (1 recording(s))
Networks: 30 epochs, fixed (no early stopping on the test person), 5x augmentation, class weights.

## Overall (all test people together)

| Method | Accuracy | Macro F1 |
| --- | --- | --- |
| rule | 83.2% | 0.61 |
| 1dcnn | 80.1% | 0.63 |
| lstm | 83.5% | 0.71 |

## Per test person

| Method | Test person | Reps | Accuracy | Macro F1 |
| --- | --- | --- | --- | --- |
| rule | aradhya | 204 | 87.3% | 0.62 |
| rule | aseem | 61 | 75.4% | 0.43 |
| rule | divyansh | 31 | 58.1% | 0.44 |
| rule | mirza | 127 | 86.6% | 0.56 |
| 1dcnn | aradhya | 204 | 88.7% | 0.63 |
| 1dcnn | aseem | 61 | 42.6% | 0.40 |
| 1dcnn | divyansh | 31 | 67.7% | 0.52 |
| 1dcnn | mirza | 127 | 87.4% | 0.61 |
| lstm | aradhya | 204 | 94.6% | 0.89 |
| lstm | aseem | 61 | 37.7% | 0.36 |
| lstm | divyansh | 31 | 67.7% | 0.56 |
| lstm | mirza | 127 | 91.3% | 0.77 |

## rule: per class

| Class | Precision | Recall | F1 | True count |
| --- | --- | --- | --- | --- |
| idle | 0.97 | 0.97 | 0.97 | 299 |
| correct | 0.54 | 0.54 | 0.54 | 52 |
| incorrect | 0.36 | 0.35 | 0.36 | 37 |
| cheat | 0.58 | 0.60 | 0.59 | 35 |

Confusion (rows = true, columns = predicted):

```
                 idle   correct incorrect     cheat
      idle        290         4         1         4
   correct          2        28        15         7
 incorrect          2        18        13         4
     cheat          5         2         7        21
```

Rule thresholds fitted on the training people:

- aradhya: idle > 130 deg, incorrect > 100 deg, cheat lean > 20.0 deg
- aseem: idle > 130 deg, incorrect > 75 deg, cheat lean > 30.0 deg
- divyansh: idle > 130 deg, incorrect > 70 deg, cheat lean > 30.0 deg
- mirza: idle > 130 deg, incorrect > 85 deg, cheat lean > 32.5 deg

## 1dcnn: per class

| Class | Precision | Recall | F1 | True count |
| --- | --- | --- | --- | --- |
| idle | 0.95 | 0.87 | 0.91 | 299 |
| correct | 0.63 | 0.96 | 0.76 | 52 |
| incorrect | 0.15 | 0.16 | 0.15 | 37 |
| cheat | 0.76 | 0.63 | 0.69 | 35 |

Confusion (rows = true, columns = predicted):

```
                 idle   correct incorrect     cheat
      idle        261         7        29         2
   correct          1        50         1         0
 incorrect         10        16         6         5
     cheat          2         6         5        22
```

## lstm: per class

| Class | Precision | Recall | F1 | True count |
| --- | --- | --- | --- | --- |
| idle | 0.97 | 0.87 | 0.92 | 299 |
| correct | 0.79 | 0.94 | 0.86 | 52 |
| incorrect | 0.51 | 0.51 | 0.51 | 37 |
| cheat | 0.44 | 0.71 | 0.54 | 35 |

Confusion (rows = true, columns = predicted):

```
                 idle   correct incorrect     cheat
      idle        260         5        11        23
   correct          1        49         2         0
 incorrect          2         7        19         9
     cheat          4         1         5        25
```

## Limits

- Every rep is resampled to 30 frames, so rep speed is lost: squats that are only 'too fast' cannot be told apart from good ones by any of these methods.
- Labels are acted by healthy volunteers, not patients.
