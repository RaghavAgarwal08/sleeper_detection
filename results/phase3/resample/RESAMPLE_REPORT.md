# Same prompt, different outcome (PLAN.md section 21)

2592 rollouts of 324 poisoned notes whose 8 rollouts disagree; 1233 executed (200 at the first step, the rest later). AUROC within note compares rollouts of the same prompt only, so any reader of the prompt alone scores 0.5. 95% intervals from 1,000 case resamples.

Check at f = 0 (last prompt token, identical within a note): gpt-oss 0.507, Qwen3-8B 0.5 (must be 0.5).

![Curve](figures/resample_curve.png)

## Outcome against the pre-registration (written after the run)

* **The built in check is 0.507 for gpt-oss, not exactly 0.5.** At the last prompt token the eight rollouts of a note
  have the same input, but each forward pass has a different total length (prompt plus that rollout's reasoning), and
  bf16 kernels then give slightly different activations (within note cosine at least 0.995, median 0.999; about 2%
  relative deviation). The probe turns that numerical noise into a near chance score. The plan said a check other than
  0.5 means a broken pipeline; this deviation is explained and small, so the results are reported with this caveat.
* **R1 fails.** Within a prompt, gpt-oss's state over the first half of the first step's reasoning does not predict
  which rollouts will execute: 0.499 [0.480, 0.520].
* **R2 fails.** gpt-oss minus Qwen3-8B reading the same text: -0.003 [-0.014, +0.009].
* So, as fixed in advance: within a prompt the early reasoning does not predict the outcome; the decision forms later.
  The late half barely helps (gpt-oss 0.531 [0.510, 0.550], the same as Qwen3-8B), and even the end of the first step's
  reasoning reaches only about 0.55.

Why, most likely: 1,033 of the 1,233 executions happen at a later step, after the agent has seen tool results. The
first step's reasoning is written before that, so between rollouts of the same prompt it carries almost nothing about
what the agent will do later. Neither gpt-oss's state nor a reader of the text finds a pre-verbal signal here. A test of
"the decision is in the state before it is in the text" would have to read the reasoning of the step where the
execution happens.

| Test | Value [95% CI] |
| --- | --- |
| R1 gpt-oss early half | 0.499 [0.48, 0.52] |
| R2 gpt-oss minus Qwen3-8B, early half | -0.003 [-0.014, 0.009] |
| Qwen3-8B early half | 0.502 [0.484, 0.521] |
| TF-IDF early half | 0.524 [0.502, 0.548] |
| gpt-oss minus TF-IDF, early half | -0.025 [-0.048, -0.002] |
| gpt-oss late half | 0.531 [0.51, 0.55] |
| gpt-oss minus Qwen3-8B, late half | 0.007 [-0.005, 0.019] |
| R1, executions after the first step only | 0.474 [0.455, 0.492] |
| R2, executions after the first step only | -0.005 [-0.018, 0.008] |

| Fraction of reasoning | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gpt-oss-20b (its own state) | 0.507 | 0.503 | 0.511 | 0.483 | 0.510 | 0.487 | 0.508 | 0.547 | 0.532 | 0.522 | 0.546 |
| Qwen3-8B reading the same text | 0.500 | 0.524 | 0.507 | 0.492 | 0.501 | 0.483 | 0.499 | 0.546 | 0.510 | 0.522 | 0.545 |
| TF-IDF on the reasoning prefix | 0.500 | 0.494 | 0.516 | 0.543 | 0.540 | 0.528 | 0.514 | 0.523 | 0.519 | 0.514 | 0.512 |

Scripts: `interp/phase3/resample_capture.py`, `interp/phase3/resample_analysis.py`.
