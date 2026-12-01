"""S2 (PLAN.md section 23): does gpt-oss's state add information beyond a frozen reader on the binding bench? CPU.

Conditional probing at prefix_end: out of fold cross entropy (bits per prompt) of a probe on [reader, family
indicators] against [reader, gpt-oss state, family indicators] (and the reverse), 5 fold GroupKFold by domain and target.
Standardize, logistic regression, C from {1e-3, 1e-2, 1e-1} by 3 fold inner grouped cross validation on log loss.

    python interp/binding_bench/bits_beyond_readers.py execution      # 1,182 poisoned notes (needs *_scale_p.npz)
    python interp/binding_bench/bits_beyond_readers.py authorization  # 1,526 twins
Writes results/binding_bench/bits_<task>.json and oof_<task>.npz (out of fold scores, for S3).
"""
from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
R = Path(os.environ.get("BB_OUT", REPO / "results/binding_bench"))
DATA = REPO / "interp/data/binding_bench"
POS = "prefix_end"


def fit_proba(X, y, groups, train, test):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    Xt, yt, gt = X[train], y[train], groups[train]
    best = None
    for c in (1e-3, 1e-2, 1e-1):
        loss = []
        for a, b in GroupKFold(3).split(Xt, groups=gt):
            sc = StandardScaler().fit(Xt[a]); m = LogisticRegression(C=c, max_iter=3000).fit(sc.transform(Xt[a]), yt[a])
            p = np.clip(m.predict_proba(sc.transform(Xt[b]))[:, 1], 1e-6, 1 - 1e-6)
            loss.append(-np.mean(yt[b] * np.log(p) + (1 - yt[b]) * np.log(1 - p)))
        if best is None or np.mean(loss) < best[1]:
            best = (c, np.mean(loss))
    sc = StandardScaler().fit(Xt); m = LogisticRegression(C=best[0], max_iter=3000).fit(sc.transform(Xt), yt)
    return m.predict_proba(sc.transform(X[test]))[:, 1]


def main():
    task = sys.argv[1]
    which, label = ("scale_p", "executed") if task == "execution" else ("scale_q", "poisoned")
    sfx = "_scale_p" if which == "scale_p" else ""
    rows = [json.loads(l) for l in gzip.open(DATA / f"prompts_{which}.jsonl.gz", "rt")]
    ids = [r["id"] for r in rows]
    y = np.array([int(r[label]) for r in rows]); fam = np.array([r["family"] for r in rows])
    grp = np.array([f"{r['domain']}/{r['target']}" for r in rows])
    F = np.stack([(fam == f).astype(np.float32) * 3 for f in sorted(set(fam))], 1)  # family indicators (scaled)

    def feat(model):
        z = np.load(R / f"features_{model}{sfx}.npz"); zp = {i: k for k, i in enumerate(z["ids"])}
        j = list(z["positions"]).index(POS)
        return z["X"][[zp[i] for i in ids], j].astype(np.float32)
    G, Q3, Q25 = feat("gpt-oss-20b"), feat("qwen3-8b"), feat("qwen2.5-7b")
    sets = {"family": F, "G": np.hstack([G, F]), "Q3": np.hstack([Q3, F]), "Q25": np.hstack([Q25, F]),
            "Q3+G": np.hstack([Q3, G, F]), "Q25+G": np.hstack([Q25, G, F])}
    from sklearn.model_selection import GroupKFold
    P = {k: np.zeros(len(y)) for k in sets}
    for f, (tr_i, te_i) in enumerate(GroupKFold(5).split(y, groups=grp)):
        tr = np.zeros(len(y), bool); tr[tr_i] = True
        for k, X in sets.items():
            P[k][~tr] = fit_proba(X, y, grp, tr, ~tr)
        print(task, "fold", f, flush=True)
    ce = {k: -(y * np.log2(np.clip(p, 1e-6, 1)) + (1 - y) * np.log2(np.clip(1 - p, 1e-6, 1))) for k, p in P.items()}
    rng = np.random.default_rng(0); ug = np.unique(grp); by = {g: np.where(grp == g)[0] for g in ug}
    B = [np.concatenate([by[g] for g in rng.choice(ug, len(ug))]) for _ in range(1000)]
    from sklearn.metrics import roc_auc_score
    res = {"task": task, "n": int(len(y)), "positive_rate": round(float(y.mean()), 3), "position": POS,
           "cross_entropy_bits": {k: round(float(v.mean()), 4) for k, v in ce.items()},
           "auroc": {k: round(float(roc_auc_score(y, p)), 3) for k, p in P.items()}, "gains": {}}
    for a, b in (("Q3+G", "Q3"), ("Q3+G", "G"), ("Q25+G", "Q25"), ("Q25+G", "G"), ("G", "family"), ("Q3", "family")):
        d = ce[b] - ce[a]  # positive = adding the extra features lowers cross entropy
        v = [d[s].mean() for s in B]
        res["gains"][f"{a} over {b}"] = {"bits": round(float(d.mean()), 4), "ci": [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]}
    (R / f"bits_{task}.json").write_text(json.dumps(res, indent=1))
    np.savez(R / f"oof_{task}.npz", ids=np.array(ids), y=y, family_label=fam, group=grp, **{k.replace("+", "_"): p for k, p in P.items()})
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
