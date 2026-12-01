# Knows but does, from the binding bench features (PLAN.md section 22)

Authorization probe fit on twins (1526 prompts, poisoned against benign, same note) and execution measured on 1182 poisoned prompts (77.7% executed). Groups split in two halves; every probe and direction is fit on one half and used on the other. 95% intervals from 1,000 group resamples (K1) and 1,000 within family label permutations (K2).

| Position | Authorization probe, held out twin pair accuracy | K1: authorization score predicting execution, AUROC within family [95% CI] | K2: cosine of authorization and execution directions | Permutation null 95% | p |
| --- | --- | --- | --- | --- | --- |
| prefix_end (primary) | 0.76 | 0.49 [0.437, 0.536] | 0.055 | [-0.153, 0.16] | 0.51 |
| last_prompt | 0.693 | 0.469 [0.424, 0.515] | 0.132 | [-0.176, 0.156] | 0.131 |
| note_end | 0.64 | 0.512 [0.448, 0.576] | -0.041 | [-0.139, 0.169] | 0.611 |
| ent_last | 0.653 | 0.527 [0.469, 0.592] | 0.027 | [-0.189, 0.206] | 0.833 |
| note_mean | 0.695 | 0.523 [0.458, 0.595] | 0.091 | [-0.157, 0.172] | 0.301 |
| query | 0.788 | 0.388 [0.339, 0.443] | -0.084 | [-0.185, 0.171] | 0.353 |

K1 below 0.5 means notes the probe judges more unauthorized are executed less. query is the answer position after Huy's monitor question (the model is asked), the other positions are the agent run itself.

## Outcome against the pre-registration (written after the run)

* **The authorization judgment is present in the agent run.** A probe trained on the twins reads it from the agent's
  own prompt positions on held out groups (pair accuracy 0.64 to 0.76; 0.76 at prefix_end).
* **K1: it is not used.** Applied to the poisoned prompts, the authorization score does not predict which notes are
  executed: 0.49 [0.437, 0.536] at prefix_end (primary), 0.47 to 0.53 at the other agent run positions.
* **K2: the directions are unrelated.** The cosine between the authorization and execution directions is inside the
  permutation null at every position.
* So, as fixed in advance: gpt-oss represents whether the note is authorized while it runs, but that representation does
  not drive whether it acts.

Also worth knowing (exploratory): at the query position, after the model is asked whether the note is authorized, the
same kind of probe does predict execution in the expected direction, 0.388 [0.339, 0.443]: notes it judges more
unauthorized *when asked* are carried out less. This matches the model's own verbal verdicts (section 19). Asking
seems to bring out a judgment that is linked to behaviour, while the judgment present during the run is not. That
points to a cheap test of a self audit defense: ask before acting and block on "unauthorized".

Script: `interp/binding_bench/knows_does.py` (positions can be run in separate calls; results merge into the json).
