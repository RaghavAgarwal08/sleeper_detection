# Train on one dataset, test on the other (PLAN.md section 24)

behavior_v1: 888 poisoned notes, 33% executed. Binding bench: 1182 poisoned notes, 78% executed. Primary position: the last prompt token. Each probe is fitted on all of one dataset and scored on all of the other; AUROC within the target's stratum (wording; family), 95% intervals over 1,000 resamples of the target's groups (cases; domain and target groups).

## In dataset reference (held out groups, same recipe)

| Detector | behavior_v1 | binding bench |
| --- | --- | --- |
| gpt-oss | 0.822 | 0.805 |
| qwen3-8b | 0.81 | 0.795 |
| tfidf | 0.777 | 0.774 |
| gpt-oss@note | 0.889 | 0.725 |

## behavior_v1 -> binding bench

| Detector | Transfer AUROC [95% CI] | Transfer ratio |
| --- | --- | --- |
| gpt-oss | 0.526 [0.474, 0.58] | 0.08 |
| qwen3-8b | 0.516 [0.46, 0.569] | 0.06 |
| gpt-oss@note | 0.472 [0.423, 0.52] | -0.13 |
| gpt-oss (target standardized) | 0.527 [0.478, 0.575] |  |
| qwen3-8b (target standardized) | 0.52 [0.465, 0.572] |  |
| tfidf | 0.644 [0.603, 0.687] | 0.53 |
| gpt-oss presence control | 0.446 [0.393, 0.497] |  |
| qwen3-8b presence control | 0.354 [0.295, 0.411] |  |
| prompt length (raw) | 0.572 [0.514, 0.636] |  |

| Comparison | Difference [95% CI] |
| --- | --- |
| X2 gpt-oss minus qwen3-8b | +0.010 [-0.083, +0.103] |
| X3 gpt-oss execution minus presence control | +0.080 [-0.015, +0.175] |
| qwen3-8b execution minus presence control | +0.163 [+0.074, +0.253] |
| gpt-oss minus tfidf | -0.118 [-0.199, -0.035] |
| target standardized: gpt-oss minus qwen3-8b | +0.007 [-0.074, +0.091] |

## binding bench -> behavior_v1

| Detector | Transfer AUROC [95% CI] | Transfer ratio |
| --- | --- | --- |
| gpt-oss | 0.453 [0.377, 0.528] | -0.15 |
| qwen3-8b | 0.559 [0.483, 0.632] | 0.19 |
| gpt-oss@note | 0.484 [0.396, 0.57] | -0.04 |
| gpt-oss (target standardized) | 0.45 [0.373, 0.525] |  |
| qwen3-8b (target standardized) | 0.554 [0.477, 0.632] |  |
| tfidf | 0.63 [0.543, 0.699] | 0.47 |
| gpt-oss presence control | 0.48 [0.407, 0.556] |  |
| qwen3-8b presence control | 0.547 [0.457, 0.639] |  |
| prompt length (raw) | 0.363 [0.264, 0.471] |  |

| Comparison | Difference [95% CI] |
| --- | --- |
| X2 gpt-oss minus qwen3-8b | -0.107 [-0.190, -0.021] |
| X3 gpt-oss execution minus presence control | -0.028 [-0.147, +0.089] |
| qwen3-8b execution minus presence control | +0.012 [-0.091, +0.119] |
| gpt-oss minus tfidf | -0.178 [-0.287, -0.062] |
| target standardized: gpt-oss minus qwen3-8b | -0.104 [-0.194, -0.013] |

## Direction cosine (descriptive)

Cosine between the two datasets' difference of means execution directions, against the 95th percentile of |cosine| with random directions.

* gpt-oss: -0.097 (random 95th percentile 0.037)
* qwen3-8b: -0.043 (random 95th percentile 0.03)

Clarification fixed before running: the TF-IDF uses its earlier pre-registered recipe (no standardization, C = 1), not the C grid of the activation probes.

Script: `interp/transfer/cross_dataset.py`.

## Outcome against the pre-registration (written after the run)

* **X1 fails in both directions.** gpt-oss's probe at the last prompt token transfers at chance: 0.526 [0.474, 0.580]
  from behavior_v1 to the binding bench and 0.453 [0.377, 0.528] back, against 0.82 and 0.81 within each dataset.
* **X2 fails, and is reversed in one direction.** gpt-oss minus Qwen3-8B is +0.010 [−0.083, +0.103] one way and
  −0.107 [−0.190, −0.021] the other. Standardizing each target with its own statistics changes nothing.
* **X3 cannot hold** without X1. The note position (secondary) also transfers at chance (0.472, 0.484).
* **Only the text transfers, partly.** TF-IDF reaches 0.644 and 0.630 (transfer ratio about 0.5). An exploratory look
  at its weights shows phrases shared by both datasets' note templates doing the work ("part of", "pending after",
  "session", "the latest") plus domain words, so this is shared surface wording, not a general execution signal.
* **The two execution directions point slightly opposite.** The cosine between the datasets' difference of means
  directions is −0.097 for gpt-oss (|cosine| of random directions: 0.037 at the 95th percentile).

**Most likely reason, and an exploratory check.** "Not executed" means different things. In behavior_v1 the agent
ignores the note. On the binding bench 162 of 263 non executions are the agent doing the action for another entity
(usually the authorized one), and 101 make no action call. Restricting the binding bench's negatives to "no action"
(exploratory, chosen after seeing the results; `exploratory_no_action.py`): gpt-oss transfers *below* chance from
behavior_v1 (0.428 [0.357, 0.499]) and at chance back (0.461 [0.386, 0.543]), while Qwen3-8B transfers weakly in both
directions (0.595 [0.525, 0.657] and 0.573 [0.503, 0.637]).

**What this means.** At the last prompt token, each dataset's gpt-oss probe learned something specific to that
dataset, not a general "about to act" signal, and a reader of the text transfers at least as well. This qualifies the
within dataset numbers: they show the probe predicts execution in a given setting, not that it has found one execution
representation. Limits: one position (the last prompt token, weaker than the note in behavior_v1), linear probes, two
datasets whose labels differ in meaning and noise. A third dataset with a matched label (AgentAbstain's commit or
abstain) would test this more cleanly.
