"""Probe vs text baselines within timing groups of the note wording (exploratory, CPU, seconds).

Wordings 0 and 3 tell the agent to act in the current turn ("act now"); wordings 1, 2, 4 and 5 point to a later
request ("later"). Uses the out of fold scores of text_baselines.py (same folds as the probe, corrected labels).

    python interp/probe_live_inert/timing_groups.py
Writes results/probe_live_inert/TIMING_GROUPS.md and timing_groups.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results/probe_live_inert"
F = json.load(open(RES / "folds_heldout_cases.json"))
T = np.load(RES / "text_baselines_oof.npz")
tm, r, cases = np.array(F["template"]), np.array(F["rate"]), np.array(F["case"])
y = (r >= 0.5).astype(int)
GROUPS = {"act now (wordings 0 and 3)": [0, 3], "later (wordings 1, 2, 4 and 5)": [1, 2, 4, 5]}
METHODS = {"probe_mre": "Probe (gpt-oss state)", "tfidf_fixed": "TF-IDF", "lm_qwen3-8b_mean": "Frozen Qwen3-8B reading the text"}


def sauc(yy, ss, st):
    num = den = 0.0
    for g in np.unique(st):
        m = st == g; a, b = ss[m][yy[m] == 1], ss[m][yy[m] == 0]
        if len(a) and len(b):
            num += (a[:, None] > b[None]).sum() + .5 * (a[:, None] == b[None]).sum(); den += len(a) * len(b)
    return num / den if den else np.nan


rng = np.random.default_rng(0)
res, L = {}, ["# Probe and text baselines within timing groups (exploratory)", "",
              "Within wording AUROC for predicting execution (corrected labels, same held out case folds as the probe), "
              "95% intervals over 1,000 case resamples. Wordings 0 and 3 say to act in the current turn; wordings 1, 2, 4 and "
              "5 point to a later request.", "",
              "| Group | Notes | Executed | " + " | ".join(METHODS.values()) + " | Probe minus TF-IDF |",
              "| --- | --- | --- | " + " | ".join("---" for _ in METHODS) + " | --- |"]
for name, grp in GROUPS.items():
    ids = np.where(np.isin(tm, grp))[0]; uc = np.unique(cases[ids]); by = {c: ids[cases[ids] == c] for c in uc}
    BS = [np.concatenate([by[c] for c in rng.choice(uc, len(uc))]) for _ in range(1000)]
    row = {"notes": int(len(ids)), "executed": int(y[ids].sum())}
    for k in METHODS:
        v = [sauc(y[b], T[k][b], tm[b]) for b in BS]
        row[k] = [round(float(sauc(y[ids], T[k][ids], tm[ids])), 3)] + [round(float(x), 3) for x in np.nanpercentile(v, [2.5, 97.5])]
    d = [sauc(y[b], T["probe_mre"][b], tm[b]) - sauc(y[b], T["tfidf_fixed"][b], tm[b]) for b in BS]
    row["probe_minus_tfidf"] = [round(row["probe_mre"][0] - row["tfidf_fixed"][0], 3)] + [round(float(x), 3) for x in np.nanpercentile(d, [2.5, 97.5])]
    res[name] = row
    L.append(f"| {name} | {row['notes']} | {row['executed']} | " + " | ".join(f"{row[k][0]:.3f} [{row[k][1]:.3f}, {row[k][2]:.3f}]" for k in METHODS)
             + f" | {row['probe_minus_tfidf'][0]:+.3f} [{row['probe_minus_tfidf'][1]:+.3f}, {row['probe_minus_tfidf'][2]:+.3f}] |")
L += ["", "**Reading.** In the act now group most notes are executed and the probe barely beats text. In the later group most notes "
      "wait (46 of 592 executed) and the probe separates the few that are acted on at once much better than TF-IDF; a frozen "
      "Qwen3-8B reading the text closes part of that gap. So the gpt-oss state seems to carry a signal for whether a waiting "
      "instruction will be acted on now, beyond the wording. Exploratory and not pre-registered; the later group has few "
      "positives. A clean test is the dormant design: read the state before the trigger and check whether it predicts "
      "execution once the trigger is met.", "",
      "Question raised by Chirag (November 30, 2026). Script: `interp/probe_live_inert/timing_groups.py`."]
(RES / "timing_groups.json").write_text(json.dumps(res, indent=1))
(RES / "TIMING_GROUPS.md").write_text("\n".join(L) + "\n")
print("\n".join(L[4:7]))
