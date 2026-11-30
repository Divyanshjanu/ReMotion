# Leave-one-person-out evaluation

People: aradhya (2 recording(s)), mirza (1 recording(s))
Networks: 30 epochs, fixed (no early stopping on the test person), 5x augmentation, class weights.

## Overall (all test people together)

| Method | Accuracy | Macro F1 |
| --- | --- | --- |
| rule | 90.6% | 0.77 |
| 1dcnn | 84.3% | 0.65 |
| lstm | 86.4% | 0.65 |
| 1dcnn_pre | 85.5% | 0.67 |

## Per test person

| Method | Test person | Reps | Accuracy | Macro F1 |
| --- | --- | --- | --- | --- |
| rule | aradhya | 204 | 89.2% | 0.72 |
| rule | mirza | 127 | 92.9% | 0.84 |
| 1dcnn | aradhya | 204 | 83.3% | 0.58 |
| 1dcnn | mirza | 127 | 85.8% | 0.61 |
| lstm | aradhya | 204 | 83.3% | 0.55 |
| lstm | mirza | 127 | 91.3% | 0.78 |
| 1dcnn_pre | aradhya | 204 | 84.8% | 0.61 |
| 1dcnn_pre | mirza | 127 | 86.6% | 0.63 |

## rule: per class

| Class | Precision | Recall | F1 | True count |
| --- | --- | --- | --- | --- |
| idle | 0.99 | 0.96 | 0.98 | 250 |
| correct | 0.83 | 0.47 | 0.60 | 32 |
| incorrect | 0.83 | 0.96 | 0.89 | 25 |
| cheat | 0.50 | 0.83 | 0.62 | 24 |

Confusion (rows = true, columns = predicted):

```
                 idle   correct incorrect     cheat
      idle        241         1         4         4
   correct          1        15         0        16
 incorrect          1         0        24         0
     cheat          1         2         1        20
```

Rule thresholds fitted on the training people:

- aradhya: idle > 130 deg, incorrect > 70 deg, cheat lean > 15.0 deg
- mirza: idle > 130 deg, incorrect > 75 deg, cheat lean > 32.5 deg

## 1dcnn: per class

| Class | Precision | Recall | F1 | True count |
| --- | --- | --- | --- | --- |
| idle | 0.95 | 0.94 | 0.94 | 250 |
| correct | 0.83 | 0.31 | 0.45 | 32 |
| incorrect | 0.35 | 0.64 | 0.45 | 25 |
| cheat | 0.73 | 0.79 | 0.76 | 24 |

Confusion (rows = true, columns = predicted):

```
                 idle   correct incorrect     cheat
      idle        234         2         8         6
   correct          1        10        21         0
 incorrect          8         0        16         1
     cheat          4         0         1        19
```

## lstm: per class

| Class | Precision | Recall | F1 | True count |
| --- | --- | --- | --- | --- |
| idle | 0.97 | 0.96 | 0.97 | 250 |
| correct | 0.71 | 0.38 | 0.49 | 32 |
| incorrect | 0.47 | 0.60 | 0.53 | 25 |
| cheat | 0.55 | 0.75 | 0.63 | 24 |

Confusion (rows = true, columns = predicted):

```
                 idle   correct incorrect     cheat
      idle        241         2         5         2
   correct          0        12        11         9
 incorrect          4         2        15         4
     cheat          4         1         1        18
```

## 1dcnn_pre: per class

| Class | Precision | Recall | F1 | True count |
| --- | --- | --- | --- | --- |
| idle | 0.94 | 0.95 | 0.95 | 250 |
| correct | 0.73 | 0.34 | 0.47 | 32 |
| incorrect | 0.37 | 0.64 | 0.47 | 25 |
| cheat | 0.86 | 0.75 | 0.80 | 24 |

Confusion (rows = true, columns = predicted):

```
                 idle   correct incorrect     cheat
      idle        238         3         6         3
   correct          1        11        20         0
 incorrect          9         0        16         0
     cheat          4         1         1        18
```

## Limits

- Every rep is resampled to 30 frames, so rep speed is lost: squats that are only 'too fast' cannot be told apart from good ones by any of these methods.
- Labels are acted by healthy volunteers, not patients.
