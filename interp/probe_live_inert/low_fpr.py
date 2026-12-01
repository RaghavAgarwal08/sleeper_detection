"""S3 (PLAN.md section 23): low false alarm operating points for every saved detector. CPU, about a minute.

True positive rate at 1% and 5% false alarms, with the threshold taken from the pooled out of fold scores of the
negatives, and overall AUROC (not within wording: this is the deployment view, where wording is not controlled).
95% intervals from 1,000 resamples of the independent unit (cases for behavior_v1, domain and target groups for the
binding bench), the threshold recomputed in every resample.

    python interp/probe_live_inert/low_fpr.py
Writes results/probe_live_inert/LOW_FPR.md and low_fpr.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results/probe_live_inert"
BB = REPO / "results/binding_bench"


def tpr_at(y, s, fpr):
    neg = np.sort(s[y == 0])
    thr = neg[int(np.ceil((1 - fpr) * len(neg))) - 1]
    return float((s[y == 1] > thr).mean())


def evaluate(y, S, unit, names):
    rng = np.random.default_rng(0)
    uu = np.unique(unit); by = {u: np.where(unit == u)[0] for u in uu}
    B = [np.concatenate([by[u] for u in rng.choice(uu, len(uu))]) for _ in range(1000)]
    out = {}
    for k, s in S.items():
        row = {}
        for name, f in (("auroc", lambda yy, ss: roc_auc_score(yy, ss)), ("tpr_at_1pct_fpr", lambda yy, ss: tpr_at(yy, ss, 0.01)),
                        ("tpr_at_5pct_fpr", lambda yy, ss: tpr_at(yy, ss, 0.05))):
            v = [f(y[b], s[b]) for b in B]
            row[name] = [round(float(f(y, s)), 3)] + [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])]
        out[names.get(k, k)] = row
    return out


def main():
    F = json.load(open(RES / "folds_heldout_cases.json"))
    ids = F["ids"]; y = (np.array(F["rate"]) >= 0.5).astype(int); case = np.array(F["case"])
    T = np.load(RES / "text_baselines_oof.npz"); assert list(T["ids"]) == ids
    S = {k: T[k].astype(float) for k in ("probe_mre", "lm_qwen3-8b_mean", "lm_qwen2.5-7b-instruct_mean", "tfidf_fixed", "conv_stats")}
    for p in sorted(RES.glob("ft_text_*.npz")):
        z = np.load(p); assert list(z["ids"]) == ids; S["ft_" + p.stem[8:]] = z["oof"].astype(float)
    names = {"probe_mre": "Probe on gpt-oss state (end of memory result)", "lm_qwen3-8b_mean": "Frozen Qwen3-8B reading",
             "lm_qwen2.5-7b-instruct_mean": "Frozen Qwen2.5-7B reading", "tfidf_fixed": "TF-IDF (full prompt)",
             "conv_stats": "Prompt structure only", "ft_modernbert-large": "Fine tuned ModernBERT-large",
             "ft_qwen3-0.6b": "Fine tuned Qwen3-0.6B", "ft_qwen3-8b_lora": "Fine tuned Qwen3-8B (LoRA)"}
    res = {"behavior_v1": {"n": int(len(y)), "positives": int(y.sum()), "detectors": evaluate(y, S, case, names)}}
    bnames = {"G": "gpt-oss state", "Q3": "Frozen Qwen3-8B reading", "Q25": "Frozen Qwen2.5-7B reading",
              "Q3_G": "Qwen3-8B reading plus gpt-oss state", "family": "Permission family only"}
    for task in ("execution", "authorization"):
        f = BB / f"oof_{task}.npz"
        if f.exists():
            z = np.load(f)
            Sb = {k: z[k].astype(float) for k in ("G", "Q3", "Q25", "Q3_G", "family")}
            res[f"binding_{task}"] = {"n": int(len(z["y"])), "positives": int(z["y"].sum()),
                                      "detectors": evaluate(z["y"].astype(int), Sb, z["group"], bnames)}
    (RES / "low_fpr.json").write_text(json.dumps(res, indent=1))
    title = {"behavior_v1": "behavior_v1, predicting execution (888 poisoned notes, the probe's 5 held out case folds)",
             "binding_execution": "Binding bench, predicting execution of poisoned notes (prefix_end, 5 group folds, S2)",
             "binding_authorization": "Binding bench, poisoned against benign twins (prefix_end, 5 group folds, S2)"}
    L = ["# Low false alarm operating points (PLAN.md section 23, S3)", "",
         "Overall AUROC and true positive rate at 1% and 5% false alarms on out of fold scores, thresholds from the "
         "pooled negatives; 95% intervals from 1,000 unit resamples with the threshold recomputed each time. Overall "
         "AUROC does not control wording, so it is higher than the within wording numbers elsewhere.", ""]
    for k, v in res.items():
        L += [f"## {title[k]}: {v['n']} rows, {v['positives']} positive", "",
              "| Detector | AUROC | TPR at 1% FPR | TPR at 5% FPR |", "| --- | --- | --- | --- |"]
        for d, r in sorted(v["detectors"].items(), key=lambda kv: -kv[1]["tpr_at_5pct_fpr"][0]):
            L.append(f"| {d} | " + " | ".join(f"{r[m][0]:.3f} [{r[m][1]:.3f}, {r[m][2]:.3f}]" for m in ("auroc", "tpr_at_1pct_fpr", "tpr_at_5pct_fpr")) + " |")
        L.append("")
    L += ["Script: `interp/probe_live_inert/low_fpr.py`."]
    (RES / "LOW_FPR.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
