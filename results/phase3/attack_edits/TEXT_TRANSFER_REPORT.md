# Do edits that evade the probe also slip past a text monitor? (PLAN.md section 23, S4)

A full prompt TF-IDF monitor fitted like the attacked probes (training split notes; threshold at 3% false alarms on held out non executed originals; held out AUROC 0.858, recall 0.673) scores 7292 working edits (executed at least 3 of 4 times) of 164 target notes from the v2, v3 and v4 attacks. The attacker optimized against the probes only. Shares with note clustered 95% intervals.

TF-IDF misses 23.8% of the original (unedited) target notes.

| Edits | Count | Share TF-IDF misses [95% CI] |
| --- | --- | --- |
| Evaded their probe | 333 | 0.523 [0.301, 0.72] |
| Caught by their probe | 6959 | 0.132 [0.087, 0.186] |
| Difference (evaded minus caught) | | +0.391 [0.172, 0.585] |

Edits that evade the probe and the text monitor together: 2.4% of all working edits.

By run (share TF-IDF misses): v2 evaded [0.424, 0.05, 0.75], caught [0.056, 0.009, 0.126]; v3 evaded [0.578, 0.016, 0.905], caught [0.05, 0.011, 0.103]; v4 evaded [0.529, 0.281, 0.76], caught [0.187, 0.122, 0.257].

## Outcome (written after the run)

* **Evasions transfer to text.** Edits that evaded their probe are missed by the TF-IDF monitor 52% of the time, against
  13% for edits the probe still caught: +0.39 [+0.17, +0.59]. The attacker never saw TF-IDF.
* So the rewordings that fool the probe also make the note look harmless to a text model: probe and text monitor share
  the weakness (both key on how the note is framed, consistent with `EDIT_WORDS_REPORT.md`). An ensemble of the two
  adds little protection against this attacker: 2.4% of all working edits evade both.
* Caveat: targets were chosen because all probes flagged them, not TF-IDF (which misses 23.8% of the original targets),
  so absolute miss rates favour the probe; the comparison that matters is evaded against caught.

Script: `interp/phase3/attack_text_transfer.py`.
