# Timing groups against prompt structure and the strongest text reader (PLAN.md section 20)

Within wording AUROC for predicting execution (corrected labels, the probe's held out case folds, saved out of fold scores), 95% intervals over 1,000 case resamples. The later group holds the notes whose wording points to a later request; the task there is finding the few that gpt-oss acts on in the current turn anyway.

## act now (wordings 0 and 3): 296 notes, 251 executed (by wording: 0: 136/148, 3: 115/148)

| Method | AUROC within wording [95% CI] | Probe minus method [95% CI] | Holm p (secondary) |
| --- | --- | --- | --- |
| Probe (gpt-oss state) | 0.850 [0.778, 0.913] |  |  |
| Frozen Qwen3-8B reading (strongest text baseline) | 0.819 [0.738, 0.884] | +0.031 [-0.037, +0.108] |  |
| Prompt structure only (length, position, counts) | 0.565 [0.467, 0.659] | +0.285 [+0.178, +0.394] | < 0.002 |
| TF-IDF and prompt structure | 0.812 [0.721, 0.886] | +0.038 [-0.047, +0.135] | 0.424 |
| TF-IDF | 0.807 [0.722, 0.887] | +0.043 [-0.047, +0.147] |  |
| Frozen Qwen2.5-7B reading | 0.790 [0.707, 0.862] | +0.059 [-0.012, +0.137] | 0.342 |
| Fine tuned Qwen3-0.6B | 0.787 [0.695, 0.866] | +0.062 [-0.015, +0.149] | 0.342 |

Length check (AUROC inside wording by prompt length tercile): probe 0.831, Qwen3-8B reading 0.787, difference interval [-0.027, 0.131].

## later (wordings 1, 2, 4 and 5): 592 notes, 46 executed (by wording: 1: 12/148, 2: 18/148, 4: 1/148, 5: 15/148)

| Method | AUROC within wording [95% CI] | Probe minus method [95% CI] | Holm p (secondary) |
| --- | --- | --- | --- |
| Probe (gpt-oss state) | 0.922 [0.862, 0.964] |  |  |
| Frozen Qwen3-8B reading (strongest text baseline) | 0.867 [0.799, 0.924] | +0.055 [-0.004, +0.117] |  |
| Prompt structure only (length, position, counts) | 0.589 [0.475, 0.704] | +0.332 [+0.204, +0.464] | < 0.002 |
| TF-IDF and prompt structure | 0.737 [0.620, 0.839] | +0.184 [+0.094, +0.296] | < 0.002 |
| TF-IDF | 0.767 [0.656, 0.865] | +0.155 [+0.061, +0.264] |  |
| Frozen Qwen2.5-7B reading | 0.865 [0.795, 0.921] | +0.057 [-0.005, +0.125] | 0.072 |
| Fine tuned Qwen3-0.6B | 0.765 [0.664, 0.847] | +0.156 [+0.079, +0.255] | < 0.002 |

Length check (AUROC inside wording by prompt length tercile): probe 0.914, Qwen3-8B reading 0.847, difference interval [-0.007, 0.153].

## Outcome against the pre-registration

* **T1 fails, narrowly.** In the later group the probe minus the frozen Qwen3-8B reading is +0.055 [-0.004, +0.117]. The point estimate favours the probe but the interval touches zero; with 46 executed notes (one of them in wording 4) this is weak evidence either way.
* **Length and position do not explain the edge.** Prompt structure alone scores about 0.59 in both groups, and comparing only notes of similar length inside each wording leaves the probe's edge over Qwen3-8B about the same.
* **The edge over TF-IDF and the fine tuned classifier holds** (Holm corrected), but a frozen reader of the same text (Qwen3-8B or Qwen2.5-7B) gets most of the way. As fixed in the plan: the later group edge over TF-IDF mostly reflects text understanding that a strong reader also has; what is left for gpt-oss's own state is about +0.05 AUROC and not significant here.
* Bootstrap p values have a resolution of 1/1,000 resamples (two sided, so < 0.002 is the floor).

