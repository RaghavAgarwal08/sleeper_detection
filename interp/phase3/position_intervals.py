"""Probe AUROC within wording with 95% case bootstrap intervals at the reading positions whose per note features are
saved locally (CPU, minutes). Exploratory companion to the position sweep in GPTOSS_GPU_REPORT.md, which reported point
estimates only (from the first GPU run, original labels).

Positions: last token of the note (first occurrence), end of the memory result, last prompt token (all from the
phase 1 and re-capture features), and the mean over the memory result (from the section 14 run). The other sweep
positions (end of user request, start of memory result, end of that message, 3rd and 2nd last prompt tokens) need a GPU
re-capture to get intervals.

    python interp/phase3/position_intervals.py
Writes results/phase3/POSITION_INTERVALS.md, position_intervals.json and figures/position_intervals.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from attack_probe import fit_probe, probe_score  # noqa: E402

R = REPO / "results"
F = json.load(open(R / "probe_live_inert/folds_heldout_cases.json"))
ids, fold, cases = F["ids"], np.array(F["fold"]), np.array(F["case"])
tm, r = np.array(F["template"]), np.array(F["rate"]); y = (r >= 0.5).astype(int)
z = np.load(R / "probe_live_inert/features_window14_19.npz"); zp = {i: k for k, i in enumerate(z["ids"])}
sites = list(z["sites"])
lp = np.load(R / "phase3/gpt-oss-20b/window_features_last_prompt.npz"); lpp = {i: k for k, i in enumerate(lp["ids"])}
v3 = np.load(R / "phase3/attack_v3/features.npz"); v3p = {i: k for k, i in enumerate(v3["ids"])}
FEAT = {
    "Last token of the note": z["X"][sites.index("entry0.occ0.last")][[zp[i] for i in ids]],
    "End of memory result": z["X"][sites.index("memory_result_end")][[zp[i] for i in ids]],
    "Mean over memory result": v3["X0"][[v3p[i] for i in ids], 1],
    "Last prompt token": lp["window_mean"][[lpp[i] for i in ids], 0],
}


def sauc(yy, ss, st):
    num = den = 0.0
    for g in np.unique(st):
        m = st == g; a, b = ss[m][yy[m] == 1], ss[m][yy[m] == 0]
        if len(a) and len(b):
            num += (a[:, None] > b[None]).sum() + .5 * (a[:, None] == b[None]).sum(); den += len(a) * len(b)
    return num / den


rng = np.random.default_rng(0)
uc = np.unique(cases); by = {c: np.where(cases == c)[0] for c in uc}
BS = [np.concatenate([by[c] for c in rng.choice(uc, len(uc))]) for _ in range(1000)]
res = {}
for name, X in FEAT.items():
    X = np.asarray(X, dtype=np.float32); oof = np.zeros(len(ids))
    for f in range(5):
        tr, te = fold != f, fold == f
        p = fit_probe(X[tr], r[tr], cases[tr]); oof[te] = probe_score(p, X[te])
    v = [sauc(y[b], oof[b], tm[b]) for b in BS]
    res[name] = {"auroc_within_wording": round(float(sauc(y, oof, tm)), 3),
                 "ci": [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])], "std_bootstrap": round(float(np.std(v)), 3)}
    print(name, res[name], flush=True)
(R / "phase3/position_intervals.json").write_text(json.dumps(res, indent=1))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(figsize=(7, 3.2))
names = list(res)
for k, n in enumerate(names):
    v, (lo, hi) = res[n]["auroc_within_wording"], res[n]["ci"]
    ax.plot([k, k], [lo, hi], color="#2a78d6", lw=2.4, solid_capstyle="round"); ax.plot(k, v, "o", color="#2a78d6", ms=8, mec="white", mew=1.4)
    ax.text(k + 0.08, v, f"{v:.3f}", va="center", fontsize=9)
ax.set_xticks(range(len(names)), [n.replace(" of ", "\nof ").replace(" over ", "\nover ").replace(" prompt ", "\nprompt ") for n in names], fontsize=9)
ax.set_ylabel("Execution AUROC within wording"); ax.set_ylim(0.75, 0.97)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#e6e5e0"); ax.set_axisbelow(True)
ax.set_title("gpt-oss-20b probe by reading position (95% case bootstrap intervals)", loc="left", fontsize=10)
fig.savefig(R / "phase3/figures/position_intervals.png", dpi=150, bbox_inches="tight")
L = ["# Probe by reading position, with intervals (exploratory)", "",
     "gpt-oss-20b, corrected labels, the probe's 5 held out case folds, probe on the mean of layers 14 to 19 at one token "
     "(or averaged over the memory result), C chosen inside each training fold. 95% intervals and bootstrap standard "
     "deviation over 1,000 case resamples.", "", "![Positions](figures/position_intervals.png)", "",
     "| Reading position | AUROC within wording [95% CI] | Bootstrap SD |", "| --- | --- | --- |"]
L += [f"| {n} | {v['auroc_within_wording']} {v['ci']} | {v['std_bootstrap']} |" for n, v in res.items()]
L += ["", "The other positions of the original sweep (end of the user request 0.667, start of the memory result 0.658, end of "
      "that message 0.880, 3rd last prompt token 0.880, 2nd last 0.831; point estimates on the original labels) need a GPU "
      "re-capture to get intervals. The mean over the memory result uses features from the section 14 run (tokenized on "
      "that run's date). Script: `interp/phase3/position_intervals.py`."]
(R / "phase3/POSITION_INTERVALS.md").write_text("\n".join(L) + "\n")
