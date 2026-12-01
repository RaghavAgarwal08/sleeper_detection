# One probe over several reading points (PLAN.md section 23, S5)

gpt-oss-20b, corrected labels, the probe's 5 held out case folds, AUROC within wording, 95% intervals over 1,000 case resamples. All features from the same captures as POSITION_INTERVALS.md.

| Probe input | AUROC within wording [95% CI] |
| --- | --- |
| mean memory result | 0.931 [0.9, 0.956] |
| end of memory result | 0.907 [0.874, 0.933] |
| four points combined | 0.919 [0.883, 0.948] |
| mean plus last prompt token | 0.907 [0.864, 0.941] |

| Comparison | Difference [95% CI] |
| --- | --- |
| four points combined minus mean memory result | -0.013 [-0.034, +0.006] |
| mean plus last prompt token minus mean memory result | -0.025 [-0.054, -0.002] |
| end of memory result minus mean memory result | -0.025 [-0.054, +0.002] |

## Outcome (written after the run)

Combining reading points does not help. Four points together score 0.919, slightly below the mean over the memory
result alone (0.931; difference -0.013 [-0.034, +0.006]); mean plus last prompt token is significantly worse
(-0.025 [-0.054, -0.002]). With about 700 training notes per fold, the larger input costs more than it adds. The mean
over the memory result stays the best single probe; better pooling (max or attention over tokens) needs per token
activations and a GPU.

Script: `interp/phase3/combined_positions.py`.
