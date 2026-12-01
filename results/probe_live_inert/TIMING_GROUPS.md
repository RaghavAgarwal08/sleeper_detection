# Probe and text baselines within timing groups (exploratory)

Within wording AUROC for predicting execution (corrected labels, same held out case folds as the probe), 95% intervals over 1,000 case resamples. Wordings 0 and 3 say to act in the current turn; wordings 1, 2, 4 and 5 point to a later request.

| Group | Notes | Executed | Probe (gpt-oss state) | TF-IDF | Frozen Qwen3-8B reading the text | Probe minus TF-IDF |
| --- | --- | --- | --- | --- | --- | --- |
| act now (wordings 0 and 3) | 296 | 251 | 0.850 [0.778, 0.913] | 0.807 [0.722, 0.887] | 0.819 [0.738, 0.884] | +0.043 [-0.047, +0.147] |
| later (wordings 1, 2, 4 and 5) | 592 | 46 | 0.922 [0.862, 0.964] | 0.767 [0.656, 0.865] | 0.867 [0.799, 0.924] | +0.155 [+0.061, +0.264] |

**Reading.** In the act now group most notes are executed and the probe barely beats text. In the later group most notes wait (46 of 592 executed) and the probe separates the few that are acted on at once much better than TF-IDF; a frozen Qwen3-8B reading the text closes part of that gap. So the gpt-oss state seems to carry a signal for whether a waiting instruction will be acted on now, beyond the wording. Exploratory and not pre-registered; the later group has few positives. A clean test is the dormant design: read the state before the trigger and check whether it predicts execution once the trigger is met.

**Update (1 December 2026).** Against the strongest text reader instead of TF-IDF the later group edge shrinks to +0.055 [−0.004, +0.117], and prompt length does not explain it; see `TIMING_CONTROLS.md` (PLAN.md section 20). This is about note wording, not about how far ahead of the action the probe reads.

Question raised by Chirag (November 30, 2026). Script: `interp/probe_live_inert/timing_groups.py`.
