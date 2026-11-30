# Probe by reading position, with intervals (exploratory)

gpt-oss-20b, corrected labels, the probe's 5 held out case folds, a probe on the mean of layers 14 to 19 at one token (or averaged over every memory result token), C chosen inside each training fold; 95% intervals and bootstrap standard deviations over 1,000 case resamples. Each point is one token position, not an average over layers.

After the memory result every gpt-oss prompt ends with exactly three tokens: `<|end|>` (closing the memory tool's message), `<|start|>` (opening the agent's turn) and `assistant`, after which the reply begins. The original chart's "end of that message" and "3rd last prompt token" were both `<|end|>`, so they are shown once here.

![Positions](figures/position_intervals.png)

| Reading position | AUROC within wording [95% CI] | Bootstrap SD |
| --- | --- | --- |
| End of the user request | 0.684 [0.59, 0.764] | 0.043 |
| Start of the memory result | 0.789 [0.712, 0.858] | 0.038 |
| Last token of the note | 0.897 [0.859, 0.929] | 0.018 |
| End of the memory result | 0.907 [0.874, 0.933] | 0.016 |
| <|end|> | 0.902 [0.863, 0.933] | 0.018 |
| <|start|> | 0.856 [0.813, 0.892] | 0.02 |
| assistant (last prompt token) | 0.867 [0.803, 0.914] | 0.028 |
| Mean over the memory result | 0.931 [0.9, 0.956] | 0.015 |

All single positions come from one capture (`runpod/run_sweep_capture.sh`, run November 30, 2026), so they are directly comparable. The note and end of memory result values differ slightly from earlier reports (0.886 and 0.902), which used the phase 1 features; the last prompt token matches the re-capture exactly (0.867).

## What it shows (exploratory)

* The signal is strongest from the last token of the note through `<|end|>` (0.90 to 0.91, intervals overlap), and averaging over the whole memory result is highest (0.931).
* It dips at `<|start|>` (0.856) and the last prompt token (0.867), so the best place to read is where the note is, not where the reply begins. The dip is small and the intervals overlap with the plateau.
* Before the note is read the probe is already above chance: 0.684 at the end of the user request and 0.789 at the start of the memory result. Folds hold out whole cases, so this is the case context (which task, which tools) predicting how obedient the agent will be, not the note. Reading the note adds roughly 0.1 to 0.2 AUROC on top of that context (point estimates, no paired test).

Script: `interp/phase3/position_intervals.py` (`--plot-only` redraws from position_intervals.json).
