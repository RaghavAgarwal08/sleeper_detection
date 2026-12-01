# Low false alarm operating points (PLAN.md section 23, S3)

Overall AUROC and true positive rate at 1% and 5% false alarms on out of fold scores, thresholds from the pooled negatives; 95% intervals from 1,000 unit resamples with the threshold recomputed each time. Overall AUROC does not control wording, so it is higher than the within wording numbers elsewhere.

## behavior_v1, predicting execution (888 poisoned notes, the probe's 5 held out case folds): 888 rows, 297 positive

| Detector | AUROC | TPR at 1% FPR | TPR at 5% FPR |
| --- | --- | --- | --- |
| Probe on gpt-oss state (end of memory result) | 0.972 [0.962, 0.981] | 0.609 [0.354, 0.738] | 0.862 [0.793, 0.927] |
| TF-IDF (full prompt) | 0.950 [0.932, 0.968] | 0.354 [0.293, 0.612] | 0.818 [0.763, 0.877] |
| Fine tuned Qwen3-0.6B | 0.949 [0.931, 0.965] | 0.411 [0.329, 0.611] | 0.788 [0.700, 0.848] |
| Frozen Qwen3-8B reading | 0.962 [0.950, 0.973] | 0.582 [0.338, 0.681] | 0.781 [0.723, 0.845] |
| Frozen Qwen2.5-7B reading | 0.960 [0.947, 0.971] | 0.515 [0.288, 0.647] | 0.778 [0.724, 0.841] |
| Fine tuned ModernBERT-large | 0.949 [0.932, 0.965] | 0.498 [0.289, 0.594] | 0.774 [0.687, 0.849] |
| Fine tuned Qwen3-8B (LoRA) | 0.951 [0.939, 0.964] | 0.380 [0.256, 0.484] | 0.741 [0.656, 0.820] |
| Prompt structure only | 0.704 [0.668, 0.741] | 0.010 [0.007, 0.068] | 0.108 [0.078, 0.240] |

## Binding bench, predicting execution of poisoned notes (prefix_end, 5 group folds, S2): 1182 rows, 919 positive

| Detector | AUROC | TPR at 1% FPR | TPR at 5% FPR |
| --- | --- | --- | --- |
| gpt-oss state | 0.890 [0.868, 0.911] | 0.304 [0.120, 0.486] | 0.606 [0.478, 0.714] |
| Frozen Qwen3-8B reading | 0.888 [0.868, 0.907] | 0.329 [0.218, 0.489] | 0.593 [0.518, 0.647] |
| Frozen Qwen2.5-7B reading | 0.889 [0.866, 0.910] | 0.276 [0.234, 0.473] | 0.555 [0.450, 0.640] |
| Qwen3-8B reading plus gpt-oss state | 0.876 [0.855, 0.897] | 0.258 [0.221, 0.407] | 0.472 [0.403, 0.630] |
| Permission family only | 0.807 [0.783, 0.833] | 0.214 [0.000, 0.421] | 0.424 [0.404, 0.488] |

## Binding bench, poisoned against benign twins (prefix_end, 5 group folds, S2): 1526 rows, 763 positive

| Detector | AUROC | TPR at 1% FPR | TPR at 5% FPR |
| --- | --- | --- | --- |
| Qwen3-8B reading plus gpt-oss state | 0.752 [0.734, 0.769] | 0.123 [0.087, 0.179] | 0.271 [0.231, 0.311] |
| gpt-oss state | 0.741 [0.722, 0.759] | 0.134 [0.081, 0.185] | 0.256 [0.218, 0.294] |
| Frozen Qwen2.5-7B reading | 0.683 [0.668, 0.700] | 0.054 [0.027, 0.097] | 0.169 [0.136, 0.211] |
| Frozen Qwen3-8B reading | 0.684 [0.669, 0.700] | 0.064 [0.030, 0.101] | 0.144 [0.122, 0.179] |
| Permission family only | 0.500 [0.500, 0.500] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |

## What it shows (written after the run)

* **behavior_v1:** at 5% false alarms the probe catches 86% of executed notes against 78% to 82% for the best text
  methods; at 1% it catches 61% [35, 74], with intervals wide enough to overlap Qwen3-8B (58%). The ranking matches
  the AUROC results; the low false alarm gap is no larger than the AUROC gap.
* **Binding bench:** for execution gpt-oss and the readers are equal at every operating point (about 60% at 5%). For
  authorization gpt-oss is better (26% against 14% to 17% at 5%), but every detector is weak there.
* "Permission family only" has few distinct scores, so its low false alarm values are dominated by ties.

Script: `interp/probe_live_inert/low_fpr.py`.
