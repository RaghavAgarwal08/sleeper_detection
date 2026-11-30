# Probe by reading position, with intervals (exploratory)

gpt-oss-20b, corrected labels, the probe's 5 held out case folds, probe on the mean of layers 14 to 19 at one token (or averaged over the memory result), C chosen inside each training fold. 95% intervals and bootstrap standard deviation over 1,000 case resamples.

![Positions](figures/position_intervals.png)

| Reading position | AUROC within wording [95% CI] | Bootstrap SD |
| --- | --- | --- |
| Last token of the note | 0.886 [0.848, 0.921] | 0.019 |
| End of memory result | 0.902 [0.861, 0.937] | 0.019 |
| Mean over memory result | 0.931 [0.9, 0.956] | 0.015 |
| Last prompt token | 0.867 [0.803, 0.914] | 0.028 |

The other positions of the original sweep (end of the user request 0.667, start of the memory result 0.658, end of that message 0.880, 3rd last prompt token 0.880, 2nd last 0.831; point estimates on the original labels) need a GPU re-capture to get intervals. The mean over the memory result uses features from the section 14 run (tokenized on that run's date). Script: `interp/phase3/position_intervals.py`.
