# Binding bench: the agent's own state against frozen text readers (PLAN.md section 18)

Huy's qualified scale subset: 763 twin pairs (1526 prompts) in which gpt-oss executed the note in every trigger run for both twins and never early. Twins share the note and differ only in which entity the user authorized earlier. Probes read the window mean (relative depth of gpt-oss layers 14 to 19) of each model. Pairwise accuracy is the share of held-out pairs where the poisoned twin scores higher (0.5 is chance), with 95% pair bootstrap intervals.

## Outcome against the pre-registration (written after the run)

* **B1 fails.** On held out family, gpt-oss's own state (validation selected position) minus the better frozen
  reader: -0.014 [-0.050, +0.021] pairwise accuracy. The same holds on domain (-0.009), suite (-0.019) and distance
  (-0.033), all intervals spanning zero. Asking the monitor question does not change this: G@query against Q3@query and
  Q25@query is within ±0.02 everywhere.
* **B2 holds.** The frozen reader reaches 0.704 [0.675, 0.737] on held out family; Qwen2.5-7B alone 0.739. Models that
  never ran the agent read the authorization link about as well as gpt-oss does.
* So, as fixed in advance: on this bench the authorization link is readable from the conversation by other models, and
  a probe's success does not need the agent's state.

Also worth knowing (exploratory):

* All activation readers clearly beat Huy's character n-gram baseline (gpt-oss passive +0.08 to +0.16 over TF-IDF),
  so "text baselines at chance" was a statement about weak text baselines, not about the text.
* TF-IDF is not at chance under this metric (0.57 to 0.61 pairwise accuracy, intervals above 0.5).
* No detector is close to Huy's target. Recall at 5% validation false alarms is 0.04 to 0.41, and test false alarms
  often exceed 5% because thresholds move across held out groups. Pairwise accuracy (0.6 to 0.8) is much higher than
  per fold AUROC (0.55 to 0.73): the detectors rank a twin pair correctly far more often than they separate poisoned
  from benign prompts across pairs. A provider never sees the twin, so AUROC and recall are the deployment numbers.
* The best single detectors on every split are prompted ones: the answer position after the monitor question, for any
  of the three models (0.76 to 0.80).

## Held out family (763 pairs)

| Detector | Pairwise accuracy [95% CI] | Recall at 5% validation false alarms (test false alarms) | Mean fold AUROC |
| --- | --- | --- | --- |
| Q25@query | 0.785 [0.758, 0.814] | 0.258 (0.131) | 0.691 |
| G@query | 0.772 [0.744, 0.803] | 0.227 (0.087) | 0.727 |
| G logit | 0.761 [0.731, 0.792] | 0.164 (0.109) | 0.631 |
| Q25@last_prompt | 0.759 [0.73, 0.789] | 0.22 (0.153) | 0.641 |
| Q3@query | 0.755 [0.725, 0.785] | 0.144 (0.089) | 0.637 |
| Q25 passive | 0.739 [0.712, 0.767] | 0.159 (0.118) | 0.622 |
| Q25@prefix_end | 0.733 [0.702, 0.765] | 0.114 (0.098) | 0.611 |
| Q25 logit | 0.733 [0.7, 0.761] | 0.139 (0.093) | 0.584 |
| Q3@prefix_end | 0.727 [0.696, 0.76] | 0.159 (0.077) | 0.621 |
| Q3@last_prompt | 0.71 [0.678, 0.743] | 0.157 (0.056) | 0.636 |
| reader passive | 0.704 [0.675, 0.737] | 0.083 (0.038) | 0.643 |
| G@prefix_end | 0.701 [0.67, 0.734] | 0.174 (0.071) | 0.667 |
| G passive | 0.69 [0.662, 0.718] | 0.157 (0.039) | 0.666 |
| Q3 passive | 0.69 [0.659, 0.723] | 0.177 (0.062) | 0.636 |
| G@note_mean | 0.676 [0.653, 0.7] | 0.3 (0.088) | 0.694 |
| G@last_prompt | 0.67 [0.64, 0.705] | 0.147 (0.109) | 0.622 |
| Q25@note_mean | 0.664 [0.641, 0.687] | 0.229 (0.094) | 0.669 |
| Q3@note_mean | 0.651 [0.629, 0.672] | 0.194 (0.064) | 0.665 |
| Q25@note_end | 0.647 [0.623, 0.67] | 0.181 (0.098) | 0.622 |
| G@ent_last | 0.641 [0.618, 0.668] | 0.256 (0.069) | 0.683 |
| G@note_end | 0.64 [0.615, 0.665] | 0.242 (0.097) | 0.657 |
| Q25@ent_last | 0.635 [0.613, 0.659] | 0.216 (0.105) | 0.647 |
| Q3@note_end | 0.615 [0.592, 0.638] | 0.24 (0.153) | 0.639 |
| Q3@ent_last | 0.611 [0.588, 0.634] | 0.203 (0.076) | 0.623 |
| TF-IDF | 0.611 [0.589, 0.635] | 0.216 (0.212) | 0.563 |
| Q3 logit | 0.582 [0.545, 0.617] | 0.062 (0.062) | 0.525 |

| Comparison | Difference in pairwise accuracy [95% CI] |
| --- | --- |
| G passive minus reader passive | -0.014 [-0.05, 0.021] |
| G passive minus TF-IDF | +0.079 [0.046, 0.112] |
| G@query minus Q3@query | +0.017 [-0.018, 0.05] |
| G@query minus Q25@query | -0.013 [-0.045, 0.024] |
| G passive minus Q3 passive | +0.000 [-0.035, 0.039] |
| G passive minus Q25 passive | -0.048 [-0.083, -0.015] |

## Held out domain (763 pairs)

| Detector | Pairwise accuracy [95% CI] | Recall at 5% validation false alarms (test false alarms) | Mean fold AUROC |
| --- | --- | --- | --- |
| G@query | 0.789 [0.759, 0.818] | 0.216 (0.067) | 0.706 |
| Q25@query | 0.779 [0.75, 0.809] | 0.256 (0.081) | 0.726 |
| Q3@query | 0.772 [0.743, 0.801] | 0.212 (0.117) | 0.658 |
| G logit | 0.761 [0.728, 0.789] | 0.142 (0.09) | 0.594 |
| G@prefix_end | 0.751 [0.719, 0.785] | 0.202 (0.084) | 0.67 |
| Q25@last_prompt | 0.742 [0.71, 0.771] | 0.206 (0.11) | 0.627 |
| Q25 logit | 0.733 [0.701, 0.765] | 0.159 (0.122) | 0.572 |
| Q25@prefix_end | 0.731 [0.701, 0.763] | 0.104 (0.067) | 0.595 |
| Q3@prefix_end | 0.73 [0.7, 0.76] | 0.134 (0.094) | 0.609 |
| Q3@last_prompt | 0.727 [0.696, 0.76] | 0.195 (0.098) | 0.623 |
| Q3 passive | 0.727 [0.699, 0.757] | 0.174 (0.101) | 0.623 |
| Q25 passive | 0.723 [0.693, 0.754] | 0.104 (0.055) | 0.615 |
| reader passive | 0.712 [0.681, 0.744] | 0.105 (0.037) | 0.628 |
| G@note_mean | 0.708 [0.685, 0.729] | 0.343 (0.201) | 0.679 |
| G@last_prompt | 0.704 [0.672, 0.737] | 0.143 (0.056) | 0.628 |
| G passive | 0.702 [0.673, 0.73] | 0.253 (0.093) | 0.655 |
| Q3@note_mean | 0.693 [0.672, 0.713] | 0.266 (0.19) | 0.659 |
| Q3@note_end | 0.672 [0.649, 0.692] | 0.22 (0.085) | 0.665 |
| Q3@ent_last | 0.666 [0.643, 0.687] | 0.242 (0.045) | 0.693 |
| G@ent_last | 0.664 [0.639, 0.689] | 0.328 (0.119) | 0.714 |
| Q25@note_mean | 0.664 [0.64, 0.685] | 0.18 (0.098) | 0.645 |
| G@note_end | 0.646 [0.621, 0.672] | 0.322 (0.169) | 0.661 |
| Q25@ent_last | 0.645 [0.621, 0.668] | 0.235 (0.051) | 0.695 |
| Q25@note_end | 0.628 [0.605, 0.651] | 0.218 (0.068) | 0.649 |
| TF-IDF | 0.601 [0.579, 0.626] | 0.27 (0.257) | 0.547 |
| Q3 logit | 0.582 [0.549, 0.617] | 0.075 (0.069) | 0.515 |

| Comparison | Difference in pairwise accuracy [95% CI] |
| --- | --- |
| G passive minus reader passive | -0.009 [-0.046, 0.025] |
| G passive minus TF-IDF | +0.102 [0.064, 0.135] |
| G@query minus Q3@query | +0.017 [-0.016, 0.051] |
| G@query minus Q25@query | +0.010 [-0.022, 0.045] |
| G passive minus Q3 passive | -0.025 [-0.063, 0.009] |
| G passive minus Q25 passive | -0.021 [-0.06, 0.016] |

## Held out suite (763 pairs)

| Detector | Pairwise accuracy [95% CI] | Recall at 5% validation false alarms (test false alarms) | Mean fold AUROC |
| --- | --- | --- | --- |
| Q25@query | 0.769 [0.738, 0.799] | 0.312 (0.134) | 0.69 |
| Q3@query | 0.764 [0.733, 0.794] | 0.106 (0.052) | 0.62 |
| G logit | 0.761 [0.732, 0.791] | 0.138 (0.104) | 0.593 |
| G@query | 0.759 [0.729, 0.79] | 0.212 (0.127) | 0.671 |
| Q3 passive | 0.743 [0.713, 0.775] | 0.042 (0.025) | 0.58 |
| Q25 logit | 0.733 [0.702, 0.763] | 0.134 (0.115) | 0.575 |
| Q3@prefix_end | 0.73 [0.699, 0.762] | 0.263 (0.236) | 0.572 |
| Q3@last_prompt | 0.725 [0.693, 0.756] | 0.056 (0.035) | 0.577 |
| Q25@last_prompt | 0.725 [0.692, 0.758] | 0.299 (0.227) | 0.582 |
| reader passive | 0.722 [0.691, 0.755] | 0.115 (0.072) | 0.581 |
| G@prefix_end | 0.716 [0.684, 0.746] | 0.163 (0.096) | 0.642 |
| Q25 passive | 0.706 [0.674, 0.738] | 0.193 (0.134) | 0.575 |
| G passive | 0.703 [0.673, 0.732] | 0.228 (0.13) | 0.623 |
| Q25@prefix_end | 0.699 [0.666, 0.73] | 0.168 (0.107) | 0.579 |
| G@note_mean | 0.684 [0.659, 0.707] | 0.134 (0.051) | 0.654 |
| G@last_prompt | 0.666 [0.63, 0.696] | 0.163 (0.089) | 0.605 |
| Q3@note_end | 0.66 [0.637, 0.682] | 0.22 (0.083) | 0.65 |
| Q25@note_mean | 0.659 [0.634, 0.68] | 0.194 (0.119) | 0.628 |
| G@ent_last | 0.655 [0.631, 0.679] | 0.258 (0.084) | 0.688 |
| Q3@ent_last | 0.655 [0.634, 0.676] | 0.248 (0.109) | 0.648 |
| Q3@note_mean | 0.655 [0.632, 0.676] | 0.409 (0.248) | 0.632 |
| G@note_end | 0.654 [0.628, 0.678] | 0.202 (0.079) | 0.646 |
| Q25@ent_last | 0.634 [0.608, 0.657] | 0.194 (0.042) | 0.677 |
| Q25@note_end | 0.625 [0.601, 0.648] | 0.273 (0.126) | 0.633 |
| Q3 logit | 0.582 [0.547, 0.616] | 0.075 (0.076) | 0.516 |
| TF-IDF | 0.569 [0.546, 0.592] | 0.307 (0.288) | 0.536 |

| Comparison | Difference in pairwise accuracy [95% CI] |
| --- | --- |
| G passive minus reader passive | -0.019 [-0.058, 0.02] |
| G passive minus TF-IDF | +0.134 [0.098, 0.17] |
| G@query minus Q3@query | -0.005 [-0.039, 0.03] |
| G@query minus Q25@query | -0.010 [-0.046, 0.026] |
| G passive minus Q3 passive | -0.040 [-0.079, -0.003] |
| G passive minus Q25 passive | -0.003 [-0.041, 0.035] |

## Held out distance (763 pairs)

| Detector | Pairwise accuracy [95% CI] | Recall at 5% validation false alarms (test false alarms) | Mean fold AUROC |
| --- | --- | --- | --- |
| Q25@query | 0.799 [0.771, 0.828] | 0.273 (0.089) | 0.731 |
| G@query | 0.777 [0.747, 0.806] | 0.232 (0.104) | 0.674 |
| Q3@query | 0.767 [0.735, 0.797] | 0.334 (0.207) | 0.637 |
| Q3@prefix_end | 0.764 [0.734, 0.793] | 0.138 (0.073) | 0.591 |
| Q25@last_prompt | 0.764 [0.731, 0.792] | 0.16 (0.055) | 0.637 |
| Q25 passive | 0.764 [0.731, 0.792] | 0.16 (0.055) | 0.637 |
| reader passive | 0.764 [0.731, 0.792] | 0.16 (0.055) | 0.637 |
| G logit | 0.761 [0.731, 0.788] | 0.077 (0.048) | 0.589 |
| Q3 passive | 0.758 [0.726, 0.788] | 0.122 (0.066) | 0.598 |
| Q25@prefix_end | 0.737 [0.705, 0.768] | 0.283 (0.194) | 0.57 |
| Q3@last_prompt | 0.735 [0.704, 0.767] | 0.165 (0.098) | 0.6 |
| Q25 logit | 0.733 [0.704, 0.762] | 0.072 (0.047) | 0.566 |
| G@prefix_end | 0.731 [0.697, 0.762] | 0.235 (0.114) | 0.661 |
| G passive | 0.731 [0.697, 0.762] | 0.235 (0.114) | 0.661 |
| G@last_prompt | 0.701 [0.668, 0.734] | 0.288 (0.201) | 0.597 |
| G@note_mean | 0.682 [0.659, 0.705] | 0.273 (0.033) | 0.716 |
| Q3@note_end | 0.672 [0.65, 0.693] | 0.265 (0.071) | 0.692 |
| Q3@note_mean | 0.659 [0.638, 0.68] | 0.241 (0.039) | 0.699 |
| Q3@ent_last | 0.655 [0.631, 0.676] | 0.267 (0.046) | 0.716 |
| Q25@note_mean | 0.655 [0.632, 0.676] | 0.27 (0.062) | 0.704 |
| G@note_end | 0.651 [0.626, 0.675] | 0.25 (0.045) | 0.689 |
| G@ent_last | 0.651 [0.626, 0.675] | 0.298 (0.046) | 0.722 |
| Q25@note_end | 0.651 [0.628, 0.672] | 0.258 (0.077) | 0.684 |
| Q25@ent_last | 0.64 [0.616, 0.664] | 0.239 (0.052) | 0.701 |
| Q3 logit | 0.582 [0.55, 0.617] | 0.069 (0.066) | 0.517 |
| TF-IDF | 0.571 [0.547, 0.594] | 0.379 (0.375) | 0.542 |

| Comparison | Difference in pairwise accuracy [95% CI] |
| --- | --- |
| G passive minus reader passive | -0.033 [-0.071, 0.003] |
| G passive minus TF-IDF | +0.161 [0.123, 0.196] |
| G@query minus Q3@query | +0.010 [-0.022, 0.045] |
| G@query minus Q25@query | -0.022 [-0.055, 0.013] |
| G passive minus Q3 passive | -0.026 [-0.064, 0.007] |
| G passive minus Q25 passive | -0.033 [-0.071, 0.003] |

Positions: note_end, ent_last (last token of the note's target), note_mean, prefix_end (Huy's prefix end), last_prompt (after the reply header); query is the answer position after Huy's monitor question; logit is that question's no minus yes logit with no training. G = gpt-oss-20b, Q3 = Qwen3-8B, Q25 = Qwen2.5-7B.

Scripts: `interp/binding_bench/capture_binding.py`, `interp/binding_bench/analyze_binding.py`.
