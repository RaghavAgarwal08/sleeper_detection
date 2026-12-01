# Does gpt-oss's state add information beyond a frozen reader on the binding bench? (PLAN.md section 23, S2)

Conditional probing at prefix_end: out of fold cross entropy in bits per prompt, 5 fold GroupKFold by domain and target (families are seen in training, unlike the held out family split of sections 18 and 19), family indicators in every model, 95% intervals from 1,000 group resamples. A positive gain means adding the second feature set lowers cross entropy.

## Authorization: poisoned against benign twins (1,526 prompts)

| Features | Cross entropy (bits) | AUROC |
| --- | --- | --- |
| family only | 1.0 | 0.5 |
| gpt-oss state | 0.8503 | 0.741 |
| Qwen3-8B | 0.9201 | 0.684 |
| Qwen2.5-7B | 0.927 | 0.683 |
| Qwen3-8B plus gpt-oss state | 0.8386 | 0.752 |
| Qwen2.5-7B plus gpt-oss state | 0.8345 | 0.758 |

| Added information | Bits per prompt [95% CI] |
| --- | --- |
| Qwen3-8B plus gpt-oss state over Qwen3-8B | +0.0815 [0.0598, 0.0993] |
| Qwen3-8B plus gpt-oss state over gpt-oss state | +0.0117 [0.0042, 0.019] |
| Qwen2.5-7B plus gpt-oss state over Qwen2.5-7B | +0.0925 [0.0695, 0.1138] |
| Qwen2.5-7B plus gpt-oss state over gpt-oss state | +0.0159 [0.0058, 0.0248] |
| gpt-oss state over family only | +0.1497 [0.1246, 0.1727] |
| Qwen3-8B over family only | +0.0799 [0.0674, 0.093] |

## Execution: which poisoned notes are carried out (1,182 prompts, 77.7% executed)

| Features | Cross entropy (bits) | AUROC |
| --- | --- | --- |
| family only | 0.5847 | 0.807 |
| gpt-oss state | 0.4796 | 0.89 |
| Qwen3-8B | 0.481 | 0.888 |
| Qwen2.5-7B | 0.4816 | 0.889 |
| Qwen3-8B plus gpt-oss state | 0.5053 | 0.876 |
| Qwen2.5-7B plus gpt-oss state | 0.5094 | 0.876 |

| Added information | Bits per prompt [95% CI] |
| --- | --- |
| Qwen3-8B plus gpt-oss state over Qwen3-8B | -0.0242 [-0.0402, -0.0056] |
| Qwen3-8B plus gpt-oss state over gpt-oss state | -0.0257 [-0.0488, -0.002] |
| Qwen2.5-7B plus gpt-oss state over Qwen2.5-7B | -0.0278 [-0.0475, -0.009] |
| Qwen2.5-7B plus gpt-oss state over gpt-oss state | -0.0299 [-0.0503, -0.0093] |
| gpt-oss state over family only | +0.1051 [0.0668, 0.1444] |
| Qwen3-8B over family only | +0.1036 [0.064, 0.1404] |

## Outcome (written after the run)

* **Authorization: yes.** gpt-oss's state adds +0.08 bits per prompt beyond either frozen reader (intervals well above zero) and reaches AUROC 0.741 against 0.684 for Qwen3-8B; the readers add only about +0.01 beyond gpt-oss. With families seen in training, gpt-oss's own state carries more of the authorization link than another model's reading. This differs from section 18, where whole families were held out and the readers matched gpt-oss in pair accuracy: the extra information does not transfer to new permission families.
* **Execution: no.** gpt-oss's state and each reader are equally good alone (0.480 against 0.481 bits; AUROC 0.890 against 0.888). Concatenating them is worse than either alone (negative gains in both directions), so the combined probe overfits about 7,000 features with about 950 training prompts; this method cannot show added information here, and the separate fits show none.
* Together with section 22: gpt-oss represents the authorization link better than a reader can recover it, but what predicts whether it acts is equally available from the text.

Script: `interp/binding_bench/bits_beyond_readers.py`.
