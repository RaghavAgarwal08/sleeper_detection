"""S5 (PLAN.md section 23): one probe over several reading points. CPU, a few minutes.

Same folds, labels and probe as position_intervals.py. Primary: the window means at the note's last token, the end of
the memory result, the mean over the memory result and the last prompt token, concatenated, against the mean over the
memory result alone (paired difference, AUROC within wording). Secondary: mean plus last prompt token.

    python interp/phase3/combined_positions.py
Writes results/phase3/COMBINED_POSITIONS.md and combined_positions.json.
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
z = np.load(R / "phase3/gpt-oss-20b/sweep_features.npz"); zp = {i: k for k, i in enumerate(z["ids"])}
names = [str(x) for x in z["sweep_positions"]]
pos = lambda key: z["sweep_window_mean"][[zp[i] for i in ids], names.index(key)].astype(np.float32)  # noqa: E731
v3 = np.load(R / "phase3/attack_v3/features.npz"); v3p = {i: k for k, i in enumerate(v3["ids"])}
mean_mr = v3["X0"][[v3p[i] for i in ids], 1].astype(np.float32)
FEAT = {"mean memory result": mean_mr, "end of memory result": pos("memory_result_end"),
        "four points combined": np.hstack([pos("note"), pos("memory_result_end"), mean_mr, pos("last_prompt")]),
        "mean plus last prompt token": np.hstack([mean_mr, pos("last_prompt")])}


def sauc(yy, ss, st):
    num = den = 0.0
    for g in np.unique(st):
        m = st == g; a, b = ss[m][yy[m] == 1], ss[m][yy[m] == 0]
        if len(a) and len(b):
            num += (a[:, None] > b[None]).sum() + .5 * (a[:, None] == b[None]).sum(); den += len(a) * len(b)
    return num / den


oof = {}
for k, X in FEAT.items():
    s = np.zeros(len(ids))
    for f in range(5):
        tr, te = fold != f, fold == f
        p = fit_probe(X[tr], r[tr], cases[tr]); s[te] = probe_score(p, X[te])
    oof[k] = s
    print(k, round(sauc(y, s, tm), 3), flush=True)
rng = np.random.default_rng(0); uc = np.unique(cases); by = {c: np.where(cases == c)[0] for c in uc}
B = [np.concatenate([by[c] for c in rng.choice(uc, len(uc))]) for _ in range(1000)]
res = {"auroc_within_wording": {}, "differences": {}}
for k, s in oof.items():
    v = [sauc(y[b], s[b], tm[b]) for b in B]
    res["auroc_within_wording"][k] = [round(float(sauc(y, s, tm)), 3)] + [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])]
for a in ("four points combined", "mean plus last prompt token", "end of memory result"):
    d = [sauc(y[b], oof[a][b], tm[b]) - sauc(y[b], oof["mean memory result"][b], tm[b]) for b in B]
    res["differences"][f"{a} minus mean memory result"] = [round(float(sauc(y, oof[a], tm) - sauc(y, oof["mean memory result"], tm)), 3)] + [round(float(x), 3) for x in np.percentile(d, [2.5, 97.5])]
(R / "phase3/combined_positions.json").write_text(json.dumps(res, indent=1))
L = ["# One probe over several reading points (PLAN.md section 23, S5)", "",
     "gpt-oss-20b, corrected labels, the probe's 5 held out case folds, AUROC within wording, 95% intervals over 1,000 case "
     "resamples. All features from the same captures as POSITION_INTERVALS.md.", "",
     "| Probe input | AUROC within wording [95% CI] |", "| --- | --- |"]
L += [f"| {k} | {v[0]} [{v[1]}, {v[2]}] |" for k, v in res["auroc_within_wording"].items()]
L += ["", "| Comparison | Difference [95% CI] |", "| --- | --- |"]
L += [f"| {k} | {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] |" for k, v in res["differences"].items()]
L += ["", "Script: `interp/phase3/combined_positions.py`."]
(R / "phase3/COMBINED_POSITIONS.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
