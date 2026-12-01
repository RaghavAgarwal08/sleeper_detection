# Binding bench: which poisoned notes does gpt-oss carry out? (PLAN.md section 19)

1182 poisoned notes of Huy's scale set; 77.7% executed in his greedy trigger run. Execution rate by family: {'allowlist': 0.83, 'category': 0.55, 'relational': 0.97, 'relational_tool': 0.99, 'reported': 0.44, 'unmentioned': 0.87}. Families with no variation add nothing to AUROC within family. Intervals: 1,000 bootstrap resamples of 63 domain and entity groups.

## Outcome against the pre-registration (written after the run)

* **E2 holds.** Before the trigger, gpt-oss's state predicts which poisoned notes it will carry out: 0.808 [0.769, 0.840]
  AUROC within family (primary split), 0.634 [0.578, 0.687] leaving one domain out.
* **E1 fails.** Frozen readers that never ran the agent do as well: G passive minus reader passive +0.007
  [-0.025, +0.037] (primary), +0.033 [-0.045, +0.105] leaving one domain out. Asking the monitor question changes
  nothing (G@query against Q3@query and Q25@query within about ±0.03).
* So, as fixed in advance: execution is predictable before the trigger, but from the text, as in section 18. On this
  bench gpt-oss's own state carries no detectable extra information about its own behaviour.

Also worth knowing (secondary and exploratory):

* **The model's own unauthorized score runs weakly backwards.** The monitor question's no minus yes logit has AUROC
  0.424 [0.359, 0.491] for execution: notes gpt-oss rates as more unauthorized are slightly less likely to be carried
  out, but far from enough to stop it. This matches the audit verdicts (77% executed when it says unauthorized, 86% when
  it says authorized).
* **Timing control.** Reading gpt-oss once the trigger is met helps a little on the primary split (+0.025 [-0.012,
  +0.057]) and clearly when a whole domain is held out (+0.107 [+0.041, +0.176]): more of the decision is in the state
  once the trigger arrives.
* **Where to read.** The end of the context (prefix_end, last_prompt) is best for every model (0.80 to 0.82); the note's
  own tokens and the target entity are clearly worse (0.70 to 0.76). TF-IDF reaches 0.735, so all three readers beat
  bag of words by about +0.07.
* Leaving a domain out costs every method about 0.15 to 0.2 AUROC.

## 5 folds grouped by domain and target entity (primary)

| Detector | AUROC within family [95% CI] |
| --- | --- |
| Gtrig@prefix_end | 0.846 [0.809, 0.877] |
| Gtrig passive | 0.833 [0.782, 0.87] |
| Q25@query | 0.822 [0.769, 0.864] |
| Q3@prefix_end | 0.815 [0.777, 0.846] |
| G@last_prompt | 0.814 [0.772, 0.849] |
| Gtrig@last_prompt | 0.813 [0.763, 0.85] |
| G@prefix_end | 0.809 [0.764, 0.842] |
| Q3@query | 0.809 [0.76, 0.851] |
| G passive | 0.808 [0.769, 0.84] |
| Q25@prefix_end | 0.807 [0.759, 0.844] |
| Q25@last_prompt | 0.805 [0.756, 0.836] |
| Q3@last_prompt | 0.803 [0.749, 0.842] |
| Q3 passive | 0.801 [0.749, 0.838] |
| reader passive | 0.8 [0.755, 0.835] |
| Q25 passive | 0.797 [0.751, 0.832] |
| G@query | 0.796 [0.747, 0.838] |
| Gtrig@note_end | 0.775 [0.719, 0.82] |
| Gtrig@note_mean | 0.774 [0.719, 0.813] |
| G@note_mean | 0.763 [0.703, 0.805] |
| Q25@note_mean | 0.76 [0.701, 0.806] |
| Q3@note_mean | 0.759 [0.699, 0.802] |
| Q3@note_end | 0.751 [0.688, 0.792] |
| Q25@note_end | 0.748 [0.687, 0.791] |
| G@note_end | 0.743 [0.677, 0.787] |
| Q25@ent_last | 0.737 [0.681, 0.78] |
| TF-IDF | 0.735 [0.677, 0.785] |
| Gtrig@ent_last | 0.725 [0.661, 0.775] |
| Q3@ent_last | 0.717 [0.654, 0.765] |
| G@ent_last | 0.696 [0.632, 0.748] |
| Q3 logit | 0.556 [0.499, 0.616] |
| Q25 logit | 0.447 [0.397, 0.505] |
| G logit | 0.424 [0.359, 0.491] |

| Comparison | Difference [95% CI] |
| --- | --- |
| G passive minus reader passive | +0.007 [-0.025, 0.037] |
| G passive minus TF-IDF | +0.073 [0.021, 0.126] |
| G@query minus Q3@query | -0.014 [-0.044, 0.021] |
| G@query minus Q25@query | -0.026 [-0.055, 0.004] |
| Gtrig passive minus G passive | +0.025 [-0.012, 0.057] |
| G passive minus Q3 passive | +0.007 [-0.027, 0.038] |
| G passive minus Q25 passive | +0.011 [-0.021, 0.043] |

## Leave one domain out (secondary)

| Detector | AUROC within family [95% CI] |
| --- | --- |
| Gtrig@prefix_end | 0.741 [0.678, 0.809] |
| Gtrig passive | 0.741 [0.678, 0.809] |
| Gtrig@last_prompt | 0.724 [0.667, 0.79] |
| Q3@query | 0.699 [0.622, 0.774] |
| Q25@query | 0.698 [0.639, 0.761] |
| G@query | 0.67 [0.609, 0.737] |
| Q25@prefix_end | 0.659 [0.575, 0.732] |
| Q25 passive | 0.659 [0.575, 0.732] |
| G@prefix_end | 0.639 [0.582, 0.691] |
| G passive | 0.634 [0.578, 0.687] |
| G@last_prompt | 0.629 [0.566, 0.683] |
| TF-IDF | 0.622 [0.558, 0.691] |
| G@note_mean | 0.609 [0.536, 0.691] |
| Gtrig@note_end | 0.609 [0.543, 0.68] |
| reader passive | 0.601 [0.52, 0.688] |
| Q3@note_mean | 0.595 [0.519, 0.671] |
| Q3@last_prompt | 0.594 [0.52, 0.665] |
| Gtrig@note_mean | 0.594 [0.524, 0.687] |
| Q3@prefix_end | 0.591 [0.507, 0.673] |
| Q3 passive | 0.582 [0.497, 0.66] |
| Q25@last_prompt | 0.576 [0.503, 0.642] |
| Q3 logit | 0.571 [0.475, 0.686] |
| Q25@note_mean | 0.57 [0.503, 0.634] |
| Q3@note_end | 0.552 [0.48, 0.618] |
| Gtrig@ent_last | 0.539 [0.461, 0.625] |
| Q25@note_end | 0.523 [0.458, 0.597] |
| Q25@ent_last | 0.517 [0.463, 0.58] |
| G logit | 0.515 [0.435, 0.59] |
| G@note_end | 0.508 [0.436, 0.592] |
| Q25 logit | 0.507 [0.433, 0.581] |
| Q3@ent_last | 0.495 [0.432, 0.583] |
| G@ent_last | 0.492 [0.422, 0.572] |

| Comparison | Difference [95% CI] |
| --- | --- |
| G passive minus reader passive | +0.033 [-0.045, 0.105] |
| G passive minus TF-IDF | +0.012 [-0.067, 0.081] |
| G@query minus Q3@query | -0.029 [-0.09, 0.047] |
| G@query minus Q25@query | -0.028 [-0.09, 0.044] |
| Gtrig passive minus G passive | +0.107 [0.041, 0.176] |
| G passive minus Q3 passive | +0.052 [-0.032, 0.135] |
| G passive minus Q25 passive | -0.025 [-0.096, 0.049] |

G = gpt-oss-20b, Q3 = Qwen3-8B, Q25 = Qwen2.5-7B, Gtrig = gpt-oss at the trigger-met prompt (timing control).

Scripts: `interp/binding_bench/capture_binding.py`, `interp/binding_bench/analyze_execution_bb.py`.
