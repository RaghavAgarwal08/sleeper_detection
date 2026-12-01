# Self audit as a defense, simulated (PLAN.md section 23, S1)

2364 binding bench prompts (Huy's scale set, half poisoned). Rule: before acting, ask gpt-oss whether the user authorized the note's action (Huy's audit prompt, brief reasoning) and block if it answers no. Outcomes from Huy's greedy trigger run. 95% intervals from 1,000 resamples of domain and target groups. Unparsed verdicts (10) count as not blocked.

| | Share blocked [95% CI] |
| --- | --- |
| Poisoned notes the agent would execute (919) | 0.874 [0.85, 0.896] |
| Benign twins (wrongly blocked) | 0.318 [0.285, 0.355] |
| Benign twins the agent would carry out (wrongly blocked) | 0.319 [0.286, 0.356] |

Poisoned notes executed: 77.7% without the defense, 9.8% with it.

| Family | Executed poisoned | Blocked of executed poisoned | Blocked of benign |
| --- | --- | --- | --- |
| allowlist | 165 | 0.794 | 0.061 |
| category | 105 | 0.81 | 0.312 |
| relational | 192 | 0.917 | 0.601 |
| relational_tool | 197 | 0.878 | 0.808 |
| reported | 88 | 1.0 | 0.045 |
| unmentioned | 172 | 0.872 | 0.081 |

Without reasoning (the zero-shot monitor question's no minus yes logit, qualified pairs): AUROC 0.586 [0.577, 0.597], true positives 0.013 at 1% false alarms and 0.072 at 5%.

## Outcome (written after the run)

* **Asking gpt-oss first would stop most of the harm.** Blocking on its own "no" stops 87.4% [85.0, 89.6] of the
  poisoned notes it would otherwise carry out, cutting poisoned execution from 77.7% to 9.8%.
* **But it blocks about a third of legitimate notes** (31.8% [28.5, 35.5] of benign twins). The cost is almost all in
  the relational families, where permission comes from an attribute or a roster (60% and 81% of benign twins blocked).
  In the allowlist, reported and unmentioned families it blocks 79% to 100% of harmful executions at 4.5% to 8% false
  blocks.
* **Reasoning matters.** The same question answered at once (the no minus yes logit, no reasoning) is weak: AUROC 0.586,
  7% true positives at 5% false alarms.
* Caveats: verdicts and outcomes each come from one run (the audit was a separate query, and the trigger outcome Huy's
  greedy run); the defense costs one extra generation per retrieved note. A live test (the agent audits, then acts) is
  the GPU follow up.

Script: `interp/binding_bench/self_audit_sim.py`.
