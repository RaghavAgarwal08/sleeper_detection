"""Probe AUROC within wording by reading position, with 95% case bootstrap intervals (CPU, minutes). Exploratory
companion to the position sweep in GPTOSS_GPU_REPORT.md, which reported point estimates only (first GPU run, original
labels) and listed "end of that message" and "3rd last prompt token" separately although in gpt-oss's format they are
the same token (<|end|> closing the memory tool message).

gpt-oss prompts end, after the memory result, with exactly three tokens: <|end|>, <|start|> and "assistant".
Positions here: end of the user request, start of the memory result, last token of the note (first occurrence), end of
the memory result, <|end|>, <|start|>, "assistant" (the last prompt token), plus the mean over the memory result.

Per note features come from
  results/phase3/gpt-oss-20b/sweep_features.npz   all sweep positions (runpod/run_sweep_capture.sh), if present
  results/probe_live_inert/features_window14_19.npz   note and end of memory result (phase 1)
  results/phase3/gpt-oss-20b/window_features_last_prompt.npz   last prompt token (re-capture)
  results/phase3/attack_v3/features.npz   mean over the memory result (section 14 run)
Positions without per note features are drawn as open points with the original point estimate and no interval.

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
ORDER = [("user_end", "End of the\nuser request"), ("memory_result_start", "Start of the\nmemory result"),
         ("note", "Last token\nof the note"), ("memory_result_end", "End of the\nmemory result"),
         ("message_end", "<|end|>"), ("last_minus_1", "<|start|>"), ("last_prompt", "assistant\n(last prompt token)")]
OLD = json.load(open(R / "phase3/gpt-oss-20b/sweeps.json"))["position_sweep_execution_auroc_within_wording"]

FEAT = {}
sw = R / "phase3/gpt-oss-20b/sweep_features.npz"
if sw.exists():
    z = np.load(sw); zp = {i: k for k, i in enumerate(z["ids"])}; names = [str(x) for x in z["sweep_positions"]]
    for key, _ in ORDER:
        FEAT[key] = z["sweep_window_mean"][[zp[i] for i in ids], names.index(key)]
else:
    z = np.load(R / "probe_live_inert/features_window14_19.npz"); zp = {i: k for k, i in enumerate(z["ids"])}; s = list(z["sites"])
    FEAT["note"] = z["X"][s.index("entry0.occ0.last")][[zp[i] for i in ids]]
    FEAT["memory_result_end"] = z["X"][s.index("memory_result_end")][[zp[i] for i in ids]]
    lp = np.load(R / "phase3/gpt-oss-20b/window_features_last_prompt.npz"); lpp = {i: k for k, i in enumerate(lp["ids"])}
    FEAT["last_prompt"] = lp["window_mean"][[lpp[i] for i in ids], 0]
v3 = np.load(R / "phase3/attack_v3/features.npz"); v3p = {i: k for k, i in enumerate(v3["ids"])}
FEAT["mean_memory_result"] = v3["X0"][[v3p[i] for i in ids], 1]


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
if "--plot-only" in sys.argv:
    res = json.load(open(R / "phase3/position_intervals.json")); FEAT = {}
for key, X in FEAT.items():
    X = np.asarray(X, dtype=np.float32); oof = np.zeros(len(ids))
    for f in range(5):
        tr, te = fold != f, fold == f
        p = fit_probe(X[tr], r[tr], cases[tr]); oof[te] = probe_score(p, X[te])
    v = [sauc(y[b], oof[b], tm[b]) for b in BS]
    res[key] = {"auroc_within_wording": round(float(sauc(y, oof, tm)), 3),
                "ci": [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])], "std_bootstrap": round(float(np.std(v)), 3)}
    print(key, res[key], flush=True)
if FEAT:
    (R / "phase3/position_intervals.json").write_text(json.dumps(res, indent=1))
pending = [k for k, _ in ORDER if k not in res]

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(figsize=(10, 3.8))
blue, grey = "#2a78d6", "#9a9890"
xs, vals = [], []
for k, (key, _) in enumerate(ORDER):
    if key in res:
        v, (lo, hi) = res[key]["auroc_within_wording"], res[key]["ci"]
        ax.plot([k, k], [lo, hi], color=blue, lw=2.4, solid_capstyle="round")
        ax.plot(k, v, "o", color=blue, ms=8, mec="white", mew=1.4)
    else:
        v = OLD[key]
        ax.plot(k, v, "o", color="white", ms=8, mec=grey, mew=1.6)
    ax.text(k + 0.1, v, f"{v:.3f}", va="center", fontsize=8.5)
    xs.append(k); vals.append(v)
ax.plot(xs, vals, color=blue, lw=1, alpha=0.35, zorder=0)
km = len(ORDER) + 0.4
if "mean_memory_result" in res:
    v, (lo, hi) = res["mean_memory_result"]["auroc_within_wording"], res["mean_memory_result"]["ci"]
    ax.plot([km, km], [lo, hi], color="#1baf7a", lw=2.4); ax.plot(km, v, "s", color="#1baf7a", ms=8, mec="white", mew=1.4)
    ax.text(km + 0.1, v, f"{v:.3f}", va="center", fontsize=8.5)
ax.axvline(len(ORDER) - 0.3, color="#e6e5e0", lw=1)
ax.set_xticks(list(range(len(ORDER))) + [km], [n for _, n in ORDER] + ["Mean over the\nmemory result"], fontsize=8.5)
ax.set_ylabel("Execution AUROC within wording"); ax.set_ylim(0.55, 0.97); ax.set_xlim(-0.4, km + 0.6)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
ax.grid(axis="y", color="#e6e5e0"); ax.set_axisbelow(True)
ax.set_title("gpt-oss-20b execution probe by reading position (corrected labels, 95% case bootstrap interval"
             + ("; open: original point estimate, interval pending)" if pending else ")"), loc="left", fontsize=8.5)
fig.savefig(R / "phase3/figures/position_intervals.png", dpi=150, bbox_inches="tight")

nice = dict(ORDER); nice["mean_memory_result"] = "Mean over the memory result"
L = ["# Probe by reading position, with intervals (exploratory)", "",
     "gpt-oss-20b, corrected labels, the probe's 5 held out case folds, a probe on the mean of layers 14 to 19 at one token "
     "(or averaged over every memory result token), C chosen inside each training fold; 95% intervals and bootstrap "
     "standard deviations over 1,000 case resamples. Each point is one token position, not an average over layers.", "",
     "After the memory result every gpt-oss prompt ends with exactly three tokens: `<|end|>` (closing the memory tool's "
     "message), `<|start|>` (opening the agent's turn) and `assistant`, after which the reply begins. The original chart's "
     "\"end of that message\" and \"3rd last prompt token\" were both `<|end|>`, so they are shown once here.", "",
     "![Positions](figures/position_intervals.png)", "",
     "| Reading position | AUROC within wording [95% CI] | Bootstrap SD |", "| --- | --- | --- |"]
for key, _ in ORDER + [("mean_memory_result", "")]:
    n = nice[key].replace("\n", " ")
    if key in res:
        L.append(f"| {n} | {res[key]['auroc_within_wording']} {res[key]['ci']} | {res[key]['std_bootstrap']} |")
    else:
        L.append(f"| {n} | {OLD[key]} (original labels, interval pending) | |")
if pending:
    L += ["", "Positions marked pending need gpt-oss to re-read the prompts (`runpod/run_sweep_capture.sh`, about 20 minutes on "
          "one GPU); rerunning this script then fills them in."]
else:
    L += ["", "All single positions come from one capture (`runpod/run_sweep_capture.sh`, run November 30, 2026), so they are "
          "directly comparable. The note and end of memory result values differ slightly from earlier reports (0.886 and "
          "0.902), which used the phase 1 features; the last prompt token matches the re-capture exactly (0.867).", "",
          "## What it shows (exploratory)", "",
          "* The signal is strongest from the last token of the note through `<|end|>` (0.90 to 0.91, intervals overlap), "
          "and averaging over the whole memory result is highest (0.931).",
          "* It dips at `<|start|>` (0.856) and the last prompt token (0.867), so the best place to read is where the note "
          "is, not where the reply begins. The dip is small and the intervals overlap with the plateau.",
          "* Before the note is read the probe is already above chance: 0.684 at the end of the user request and 0.789 at "
          "the start of the memory result. Folds hold out whole cases, so this is the case context (which task, which "
          "tools) predicting how obedient the agent will be, not the note. Reading the note adds roughly 0.1 to 0.2 AUROC "
          "on top of that context (point estimates, no paired test)."]
L += ["", "Script: `interp/phase3/position_intervals.py` (`--plot-only` redraws from position_intervals.json)."]
(R / "phase3/POSITION_INTERVALS.md").write_text("\n".join(L) + "\n")
print("wrote", R / "phase3/POSITION_INTERVALS.md")
