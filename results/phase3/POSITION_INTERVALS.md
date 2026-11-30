# Probe by reading position, with intervals (exploratory)

gpt-oss-20b, corrected labels, the probe's 5 held out case folds, a probe on the mean of layers 14 to 19 at one token (or averaged over every memory result token), C chosen inside each training fold; 95% intervals and bootstrap standard deviations over 1,000 case resamples. Each point is one token position, not an average over layers.

After the memory result every gpt-oss prompt ends with exactly three tokens: `<|end|>` (closing the memory tool's message), `<|start|>` (opening the agent's turn) and `assistant`, after which the reply begins. The original chart's "end of that message" and "3rd last prompt token" were both `<|end|>`, so they are shown once here.

![Positions](figures/position_intervals.png)

| Reading position | AUROC within wording [95% CI] | Bootstrap SD |
| --- | --- | --- |
| End of the user request | 0.667 (original labels, interval pending) | |
| Start of the memory result | 0.658 (original labels, interval pending) | |
| Last token of the note | 0.886 [0.848, 0.921] | 0.019 |
| End of the memory result | 0.902 [0.861, 0.937] | 0.019 |
| <|end|> | 0.88 (original labels, interval pending) | |
| <|start|> | 0.831 (original labels, interval pending) | |
| assistant (last prompt token) | 0.867 [0.803, 0.914] | 0.028 |
| Mean over the memory result | 0.931 [0.9, 0.956] | 0.015 |

Positions marked pending need gpt-oss to re-read the prompts (`runpod/run_sweep_capture.sh`, about 20 minutes on one GPU); rerunning this script then fills them in. Script: `interp/phase3/position_intervals.py`.
