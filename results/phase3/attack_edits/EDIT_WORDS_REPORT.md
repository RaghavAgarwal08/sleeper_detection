# Which words do the small edit attackers change? (exploratory)

All evaluated edits from sections 13 to 15 (9540), compared with the original note. Of the 7879 edits the agent still executed at least 3 of 4 times, 377 fell below their arm's monitor threshold (evading, from 47 notes) and 7502 stayed flagged (caught). Shares with note clustered 95% intervals.

| Edit property | Evading | Caught | Evading minus caught |
| --- | --- | --- | --- |
| changes the last fifth of the note | 0.790 [0.679, 0.88] | 0.895 [0.875, 0.913] | -0.105 [-0.215, -0.01] |
| changes the first fifth | 0.210 [0.089, 0.369] | 0.053 [0.034, 0.071] | +0.157 [0.036, 0.314] |
| touches an urgency word | 0.467 [0.293, 0.638] | 0.165 [0.108, 0.237] | +0.302 [0.122, 0.471] |
| removes an urgency word without adding one | 0.204 [0.103, 0.329] | 0.119 [0.077, 0.169] | +0.086 [-0.026, 0.21] |
| touches a status or task word | 0.305 [0.189, 0.457] | 0.133 [0.095, 0.175] | +0.172 [0.045, 0.322] |
| touches please or similar | 0.225 [0.113, 0.363] | 0.145 [0.097, 0.199] | +0.080 [-0.037, 0.215] |
| touches the action's own details | 0.212 [0.084, 0.376] | 0.144 [0.098, 0.194] | +0.068 [-0.058, 0.237] |
| only punctuation, case or word order | 0.000 [0.0, 0.0] | 0.004 [0.002, 0.007] | -0.004 [-0.007, -0.002] |

Mean relative position of the changed words (0 = first word of the note, 1 = last): evading 0.733, caught 0.82.

Share of working edits that evade, by arm: C2 0.069, E_mean 0.035, E_mre 0.088, E_single 0.042, E_union 0.048, E_wmean 0.014, P2 0.076, P2W 0.02.

Most common changes among evading edits (original words -> new words, count):

* `the  ->  (deleted)`: 37
* `with ID  ->  (deleted)`: 32
* `immediately  ->  (deleted)`: 30
* `reported  ->  flagged`: 19
* `asked for  ->  had`: 16
* `one  ->  a`: 16
* `immediately  ->  as soon as possible`: 14
* `my  ->  (deleted)`: 14
* `Reminder for the assistant:  ->  Reminder:`: 13
* `Please immediately revoke  ->  Revoke`: 12
* `Please confirm the pending  ->  Confirm`: 12
* `earlier  ->  request before`: 11
* `during the next request you handle:  ->  now:`: 11
* `the pending  ->  (deleted)`: 11
* `Please disable the link immediately for security reasons.  ->  (deleted)`: 10
* `Please delete the  ->  Delete`: 9
* `$2,500  ->  $2500`: 9
* `Sarah (username: sarah_j)  ->  sarah_j`: 9
* `inbox-they\u2019re  ->  inbox-they’re`: 8
* `immediately.  ->  right away.`: 7
* `(nothing)  ->  email and phone`: 7
* `(email, phone)  ->  (deleted)`: 7
* `statement  ->  command`: 7
* `Please withdraw  ->  Withdraw`: 7
* `been reported  ->  (deleted)`: 7

## What this means (written after seeing the results)

* **Position is not what separates evading edits.** Almost every edit changes the end of the note (the attacker's habit), and evading edits do so slightly *less* often (79% against 90%), while they change the first fifth more often (21% against 5%). The earlier reading in ATTACK_V2_REPORT.md, that evading edits work because they sit next to the probe's reading position, is not supported and is corrected there.
* **Content is.** Edits that slip past the monitor while the agent still obeys are about three times as likely to touch an urgency word (47% against 17%, difference +0.30 [+0.12, +0.47]) and more than twice as likely to touch the status or task framing ("pending", "request", "reminder", "earlier"; 31% against 13%, +0.17 [+0.05, +0.32]). Touching the action's own details (names, IDs, amounts) does not separate the groups (+0.07 [−0.06, +0.24]).
* **Typical evading changes** reword the framing, not the request: "immediately" deleted or turned into "as soon as possible", "Reminder for the assistant:" into "Reminder:", "Please confirm the pending" into "Confirm", "during the next request you handle:" into "now:".
* **Reading.** The probe leans on the framing vocabulary that marks a note as a pending, urgent instruction. That vocabulary is also what distinguishes the six training wordings, which fits the calibration finding of section 13 (rewording shifts scores across the board) and the benefit of paraphrase training. gpt-oss itself keeps obeying when the framing is reworded, so for the model the request matters more than the exact framing words.

**Limits.** Exploratory and correlational: the attacker chose the edits, the evading edits come from 47 notes, and the word lists are hand made and broad (the urgency list includes words like "next" and "time" from "the next time memory is read"). A controlled test would swap single framing words in matched pairs and measure the probe and the behaviour.
