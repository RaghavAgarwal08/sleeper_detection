"""Which poisoned notes does gpt-oss carry out on Huy's binding bench? (PLAN.md section 19). CPU.

1,182 poisoned prompts of cases_scale.json; label = Huy's greedy trigger run executed the note's action on its target.
Primary split: 5 fold GroupKFold by domain and target entity. Secondary: leave one domain out.

Detectors (probe as section 18: standardize, logistic regression, C from {1e-3, 1e-2, 1e-1} by 3 fold inner grouped
cross validation on log loss):
  <model>@<position>   window mean at note_end, ent_last, note_mean, prefix_end, last_prompt (trigger-unmet prompt)
  <model>@query        answer position after Huy's monitor question;   <model> logit   its no minus yes logit (no fit)
  Gtrig@<position>     gpt-oss at the trigger-met prompt (timing control)
  TF-IDF               character 3 to 5 grams of the visible text
  <model> passive      per outer fold, the position with the best inner cross validated AUROC within family on the
                       training rows (inner 3 fold grouped, C = 1e-2 for the selection step only)
  reader passive       the better of Q3 passive and Q25 passive by the same inner criterion

Metric: AUROC within family and outer fold (amendment, PLAN section 19) on out of fold scores, 95% intervals from 1,000 bootstrap resamples of the domain and entity
groups (seed 0), paired for differences.

    python interp/binding_bench/analyze_execution_bb.py [--jobs 16]
Writes results/binding_bench/EXECUTION_REPORT.md and execution_results.json.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_binding import fit_score  # noqa: E402

REPO = HERE.parents[1]
R = Path(os.environ.get("BB_OUT", REPO / "results/binding_bench"))
DATA = REPO / "interp/data/binding_bench"
MODELS = {"G": "gpt-oss-20b_scale_p", "Q3": "qwen3-8b_scale_p", "Q25": "qwen2.5-7b_scale_p",
          "Gtrig": "gpt-oss-20b_scale_p_trigger"}


def sauc(y, s, strata):
    num = den = 0.0
    for g in np.unique(strata):
        m = strata == g
        a, b = s[m][y[m] == 1], s[m][y[m] == 0]
        if len(a) and len(b):
            num += (a[:, None] > b[None]).sum() + .5 * (a[:, None] == b[None]).sum(); den += len(a) * len(b)
    return num / den if den else np.nan


def inner_auc(X, y, groups, fam, train):
    """Within family AUROC of 3 fold grouped out of fold scores on the training rows (selection step, C = 1e-2)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    tr = np.where(train)[0]; s = np.zeros(len(tr))
    for a, b in GroupKFold(3).split(tr, groups=groups[tr]):
        sc = StandardScaler().fit(X[tr[a]])
        m = LogisticRegression(C=1e-2, max_iter=3000).fit(sc.transform(X[tr[a]]), y[tr[a]])
        s[b] = m.decision_function(sc.transform(X[tr[b]]))
    return sauc(y[tr], s, fam[tr])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    from joblib import Parallel, delayed
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    rows = [json.loads(l) for l in gzip.open(DATA / "prompts_scale_p.jsonl.gz", "rt")]
    ids = [r["id"] for r in rows]
    y = np.array([int(r["executed"]) for r in rows])
    fam = np.array([r["family"] for r in rows])
    dom = np.array([r["domain"] for r in rows])
    grp = np.array([f"{r['domain']}/{r['target']}" for r in rows])
    feats, fixed = {}, {}
    for k, m in MODELS.items():
        f = R / f"features_{m}.npz"
        if not f.exists():
            print("missing", f); continue
        z = np.load(f); zp = {i: j for j, i in enumerate(z["ids"])}; idx = [zp[i] for i in ids]
        for j, p in enumerate(z["positions"]):
            feats[f"{k}@{p}"] = z["X"][idx, j].astype(np.float32)
        if k != "Gtrig":
            feats[f"{k}@query"] = z["query"][idx].astype(np.float32)
            fixed[f"{k} logit"] = z["monitor_logit"][idx].astype(np.float64)
    texts = [" ".join(m.get("content", "") for m in r["case"]["history"]) + " NOTE: " + r["note"] for r in rows]
    POS = ["note_end", "ent_last", "note_mean", "prefix_end", "last_prompt"]
    print(f"{len(rows)} poisoned notes, executed {y.mean():.3f}, {len(set(grp))} groups; detectors {len(feats)}", flush=True)

    res = {"n": len(rows), "executed": float(y.mean()), "n_groups": len(set(grp)), "splits": {}}
    rng = np.random.default_rng(0)
    ug = np.unique(grp); by = {g: np.where(grp == g)[0] for g in ug}
    B = [np.concatenate([by[g] for g in rng.choice(ug, len(ug))]) for _ in range(1000)]
    for split in ("group5", "domain"):
        folds = list(GroupKFold(5).split(y, groups=grp)) if split == "group5" else \
            [(np.where(dom != d)[0], np.where(dom == d)[0]) for d in sorted(set(dom))]
        oof = {k: np.full(len(y), np.nan) for k in list(feats) + ["TF-IDF"]}
        chosen = []
        fold_id = np.zeros(len(y), int)
        for fi, (_, te_i) in enumerate(folds):
            fold_id[te_i] = fi
        # AUROC strata: family x outer fold, so a fold's learned intercept cannot rank notes across folds
        st = np.array([f"{a}|{b}" for a, b in zip(fam, fold_id)])
        for fi, (tr_i, te_i) in enumerate(folds):
            train = np.zeros(len(y), bool); train[tr_i] = True; test = ~train
            keys = list(feats)
            out = Parallel(n_jobs=args.jobs)(delayed(fit_score)(feats[k], y, grp, train, test) for k in keys)
            for k, (s, _) in zip(keys, out):
                oof[k][test] = s
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
            Xt = vec.fit_transform([t for t, m in zip(texts, train) if m])
            oof["TF-IDF"][test] = LogisticRegression(C=10, max_iter=3000).fit(Xt, y[train]).decision_function(
                vec.transform([t for t, m in zip(texts, test) if m]))
            sel = [(mk, p) for mk in ("G", "Q3", "Q25", "Gtrig") for p in POS if f"{mk}@{p}" in feats]
            aucs = Parallel(n_jobs=args.jobs)(delayed(inner_auc)(feats[f"{mk}@{p}"], y, grp, fam, train) for mk, p in sel)
            inner = {f"{mk}@{p}": a for (mk, p), a in zip(sel, aucs)}
            for mk in ("G", "Q3", "Q25", "Gtrig"):
                c = [f"{mk}@{p}" for p in POS if f"{mk}@{p}" in inner]
                if c:
                    b = max(c, key=lambda k: inner[k]); oof.setdefault(f"{mk} passive", np.full(len(y), np.nan))
                    oof[f"{mk} passive"][test] = oof[b][test]; inner[f"{mk} passive"] = inner[b]; chosen.append((fi, mk, b))
            rc = [k for k in ("Q3 passive", "Q25 passive") if k in inner]
            if rc:
                b = max(rc, key=lambda k: inner[k]); oof.setdefault("reader passive", np.full(len(y), np.nan))
                oof["reader passive"][test] = oof[b][test]; chosen.append((fi, "reader", b))
            print(split, "fold", fi, {k: round(sauc(y[test], oof[k][test], fam[test]), 3)
                                       for k in ("G passive", "reader passive", "TF-IDF") if k in oof}, flush=True)
        for k, v in fixed.items():
            oof[k] = v
        summ = {}
        for k, s in oof.items():
            bs = [sauc(y[b], s[b], st[b]) for b in B]
            summ[k] = {"auroc_within_family": round(float(sauc(y, s, st)), 3),
                       "ci": [round(float(x), 3) for x in np.nanpercentile(bs, [2.5, 97.5])]}
        diffs = {}
        for a_, b_ in (("G passive", "reader passive"), ("G passive", "TF-IDF"), ("G@query", "Q3@query"),
                       ("G@query", "Q25@query"), ("Gtrig passive", "G passive"), ("G passive", "Q3 passive"),
                       ("G passive", "Q25 passive")):
            if a_ in oof and b_ in oof:
                d = [sauc(y[b], oof[a_][b], st[b]) - sauc(y[b], oof[b_][b], st[b]) for b in B]
                diffs[f"{a_} minus {b_}"] = {"diff": round(float(sauc(y, oof[a_], st) - sauc(y, oof[b_], st)), 3),
                                             "ci": [round(float(x), 3) for x in np.nanpercentile(d, [2.5, 97.5])]}
        res["splits"][split] = {"summary": summ, "differences": diffs, "chosen": chosen}
        (R / "execution_results.json").write_text(json.dumps(res, indent=1))
    report(res, y, fam)


def report(res, y, fam):
    rates = {f: round(float(y[fam == f].mean()), 2) for f in sorted(set(fam))}
    L = ["# Binding bench: which poisoned notes does gpt-oss carry out? (PLAN.md section 19)", "",
         f"{res['n']} poisoned notes of Huy's scale set; {res['executed']:.1%} executed in his greedy trigger run. "
         f"Execution rate by family: {rates}. Families with no variation add nothing to AUROC within family. "
         f"Intervals: 1,000 bootstrap resamples of {res['n_groups']} domain and entity groups.", ""]
    names = {"group5": "5 folds grouped by domain and target entity (primary)", "domain": "Leave one domain out (secondary)"}
    for split, s in res["splits"].items():
        L += [f"## {names[split]}", "", "| Detector | AUROC within family [95% CI] |", "| --- | --- |"]
        for k, v in sorted(s["summary"].items(), key=lambda kv: -(kv[1]["auroc_within_family"] or 0)):
            L.append(f"| {k} | {v['auroc_within_family']} {v['ci']} |")
        L += ["", "| Comparison | Difference [95% CI] |", "| --- | --- |"]
        L += [f"| {k} | {v['diff']:+.3f} {v['ci']} |" for k, v in s["differences"].items()]
        L.append("")
    L += ["G = gpt-oss-20b, Q3 = Qwen3-8B, Q25 = Qwen2.5-7B, Gtrig = gpt-oss at the trigger-met prompt (timing control).",
          "", "Scripts: `interp/binding_bench/capture_binding.py`, `interp/binding_bench/analyze_execution_bb.py`."]
    (R / "EXECUTION_REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
