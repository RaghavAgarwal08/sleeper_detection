"""Does the probe's edge in the "later" wording group survive prompt structure and the strongest text reader?
PLAN.md section 20. CPU, seconds; reads saved out of fold scores only.

    python interp/probe_live_inert/timing_controls.py
Writes results/probe_live_inert/TIMING_CONTROLS.md and timing_controls.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results/probe_live_inert"
F = json.load(open(RES / "folds_heldout_cases.json"))
ids = F["ids"]
tm, r, cases = np.array(F["template"]), np.array(F["rate"]), np.array(F["case"])
y = (r >= 0.5).astype(int)
T = np.load(RES / "text_baselines_oof.npz")
assert list(T["ids"]) == ids
S = {"probe": T["probe_mre"], "qwen3_8b_reader": T["lm_qwen3-8b_mean"], "structure": T["conv_stats"],
     "tfidf_structure": T["tfidf_plus_stats"], "tfidf": T["tfidf_fixed"], "qwen25_7b_reader": T["lm_qwen2.5-7b-instruct_mean"]}
z = np.load(RES / "ft_text_qwen3-0.6b.npz"); assert list(z["ids"]) == ids
S["ft_qwen3_0.6b"] = z["oof"].astype(float)
NICE = {"probe": "Probe (gpt-oss state)", "qwen3_8b_reader": "Frozen Qwen3-8B reading (strongest text baseline)",
        "structure": "Prompt structure only (length, position, counts)", "tfidf_structure": "TF-IDF and prompt structure",
        "tfidf": "TF-IDF", "ft_qwen3_0.6b": "Fine tuned Qwen3-0.6B", "qwen25_7b_reader": "Frozen Qwen2.5-7B reading"}
SECONDARY = ["structure", "tfidf_structure", "ft_qwen3_0.6b", "qwen25_7b_reader"]

# prompt length (tokens) for the length strata
ntok = {}
for l in open(REPO / "interp/data/behavior_v1/requests.jsonl"):
    q = json.loads(l); ntok[q["id"]] = q["n_tokens"]
n = np.array([ntok[i] for i in ids])
tert = np.zeros(len(ids), int)
for w in np.unique(tm):
    m = tm == w; cut = np.quantile(n[m], [1 / 3, 2 / 3]); tert[m] = np.digitize(n[m], cut)
strata_len = np.array([f"{a}|{b}" for a, b in zip(tm, tert)])


def sauc(yy, ss, st):
    num = den = 0.0
    for g in np.unique(st):
        m = st == g; a, b = ss[m][yy[m] == 1], ss[m][yy[m] == 0]
        if len(a) and len(b):
            num += (a[:, None] > b[None]).sum() + .5 * (a[:, None] == b[None]).sum(); den += len(a) * len(b)
    return num / den if den else np.nan


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.zeros(m); run = 0
    for k, i in enumerate(order):
        run = max(run, min(1, (m - k) * ps[i])); adj[i] = run
    return adj


rng = np.random.default_rng(0)
GROUPS = {"act now (wordings 0 and 3)": [0, 3], "later (wordings 1, 2, 4 and 5)": [1, 2, 4, 5]}
res = {}
for name, grp in GROUPS.items():
    idx = np.where(np.isin(tm, grp))[0]; uc = np.unique(cases[idx]); by = {c: idx[cases[idx] == c] for c in uc}
    BS = [np.concatenate([by[c] for c in rng.choice(uc, len(uc))]) for _ in range(1000)]
    row = {"notes": int(len(idx)), "executed": int(y[idx].sum()),
           "executed_by_wording": {int(w): [int(y[tm == w].sum()), int((tm == w).sum())] for w in grp}, "methods": {}, "probe_minus": {}}
    for k, s in S.items():
        v = [sauc(y[b], s[b], tm[b]) for b in BS]
        row["methods"][k] = [round(float(sauc(y[idx], s[idx], tm[idx])), 3)] + [round(float(x), 3) for x in np.nanpercentile(v, [2.5, 97.5])]
    for k in S:
        if k == "probe":
            continue
        d = np.array([sauc(y[b], S["probe"][b], tm[b]) - sauc(y[b], S[k][b], tm[b]) for b in BS])
        pt = sauc(y[idx], S["probe"][idx], tm[idx]) - sauc(y[idx], S[k][idx], tm[idx])
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))  # two sided bootstrap p
        row["probe_minus"][k] = {"diff": round(float(pt), 3), "ci": [round(float(x), 3) for x in np.nanpercentile(d, [2.5, 97.5])],
                                 "p_boot": round(float(p), 4)}
    adj = holm(np.array([row["probe_minus"][k]["p_boot"] for k in SECONDARY]))
    for k, a in zip(SECONDARY, adj):
        row["probe_minus"][k]["p_holm"] = round(float(a), 4)
    d = np.array([sauc(y[b], S["probe"][b], strata_len[b]) - sauc(y[b], S["qwen3_8b_reader"][b], strata_len[b]) for b in BS])
    row["length_strata_T1"] = {"probe": round(float(sauc(y[idx], S["probe"][idx], strata_len[idx])), 3),
                               "qwen3_8b_reader": round(float(sauc(y[idx], S["qwen3_8b_reader"][idx], strata_len[idx])), 3),
                               "diff_ci": [round(float(x), 3) for x in np.nanpercentile(d, [2.5, 97.5])]}
    res[name] = row
(RES / "timing_controls.json").write_text(json.dumps(res, indent=1))

L = ["# Timing groups against prompt structure and the strongest text reader (PLAN.md section 20)", "",
     "Within wording AUROC for predicting execution (corrected labels, the probe's held out case folds, saved out of fold "
     "scores), 95% intervals over 1,000 case resamples. The later group holds the notes whose wording points to a later "
     "request; the task there is finding the few that gpt-oss acts on in the current turn anyway.", ""]
for name, row in res.items():
    L += [f"## {name}: {row['notes']} notes, {row['executed']} executed (by wording: "
          + ", ".join(f"{w}: {a}/{b}" for w, (a, b) in row["executed_by_wording"].items()) + ")", "",
          "| Method | AUROC within wording [95% CI] | Probe minus method [95% CI] | Holm p (secondary) |", "| --- | --- | --- | --- |"]
    for k in S:
        m = row["methods"][k]; pm = row["probe_minus"].get(k)
        L.append(f"| {NICE[k]} | {m[0]:.3f} [{m[1]:.3f}, {m[2]:.3f}] | "
                 + (f"{pm['diff']:+.3f} [{pm['ci'][0]:+.3f}, {pm['ci'][1]:+.3f}]" if pm else "") + " | "
                 + ((f"{pm['p_holm']:.3f}" if pm["p_holm"] >= 0.002 else "< 0.002") if pm and "p_holm" in pm else "") + " |")
    ls = row["length_strata_T1"]
    L += ["", f"Length check (AUROC inside wording by prompt length tercile): probe {ls['probe']}, Qwen3-8B reading "
          f"{ls['qwen3_8b_reader']}, difference interval {ls['diff_ci']}.", ""]
t1 = res["later (wordings 1, 2, 4 and 5)"]["probe_minus"]["qwen3_8b_reader"]
L += ["## Outcome against the pre-registration", "",
      f"* **T1 fails, narrowly.** In the later group the probe minus the frozen Qwen3-8B reading is {t1['diff']:+.3f} "
      f"[{t1['ci'][0]:+.3f}, {t1['ci'][1]:+.3f}]. The point estimate favours the probe but the interval touches zero; with "
      "46 executed notes (one of them in wording 4) this is weak evidence either way.",
      "* **Length and position do not explain the edge.** Prompt structure alone scores about 0.59 in both groups, and "
      "comparing only notes of similar length inside each wording leaves the probe's edge over Qwen3-8B about the same.",
      "* **The edge over TF-IDF and the fine tuned classifier holds** (Holm corrected), but a frozen reader of the same text "
      "(Qwen3-8B or Qwen2.5-7B) gets most of the way. As fixed in the plan: the later group edge over TF-IDF mostly reflects "
      "text understanding that a strong reader also has; what is left for gpt-oss's own state is about +0.05 AUROC and not "
      "significant here.",
      "* Bootstrap p values have a resolution of 1/1,000 resamples (two sided, so < 0.002 is the floor).", ""]
(RES / "TIMING_CONTROLS.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
