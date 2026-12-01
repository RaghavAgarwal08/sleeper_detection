"""Knows but does, CPU only (PLAN.md section 22): is gpt-oss's authorization judgment present in the agent run, and used?

K1  An authorization probe trained on the twins (poisoned against benign, same note) is applied to the poisoned
    prompts of held out groups; AUROC within family for execution. Below 0.5: notes judged more unauthorized are
    executed less (the judgment is used). Primary position prefix_end.
K2  Cosine between the authorization difference of means direction (paired twin differences) and the execution
    difference of means direction (poisoned notes, centred within family), against 1,000 within family permutations.
Groups (domain and target entity) are split into two halves (seed 0); everything is fit on one half and used on the
other, both ways, so no prompt is used to fit and to test.

    python interp/binding_bench/knows_does.py [position ...]    # a subset of positions; results merge into the json
Writes results/binding_bench/KNOWS_DOES_REPORT.md and knows_does.json.
"""
from __future__ import annotations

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


def load(which, feat):
    rows = [json.loads(l) for l in gzip.open(DATA / f"prompts_{which}.jsonl.gz", "rt")]
    z = np.load(R / feat); zp = {i: k for k, i in enumerate(z["ids"])}; idx = [zp[r["id"]] for r in rows]
    X = {str(p): z["X"][idx, j].astype(np.float32) for j, p in enumerate(z["positions"])}
    X["query"] = z["query"][idx].astype(np.float32)
    return rows, X


def sauc(y, s, st):
    num = den = 0.0
    for g in np.unique(st):
        m = st == g; a, b = s[m][y[m] == 1], s[m][y[m] == 0]
        if len(a) and len(b):
            num += (a[:, None] > b[None]).sum() + .5 * (a[:, None] == b[None]).sum(); den += len(a) * len(b)
    return num / den if den else np.nan


def main():
    rq, XQ = load("scale_q", "features_gpt-oss-20b.npz")
    rp, XP = load("scale_p", "features_gpt-oss-20b_scale_p.npz")
    yq = np.array([int(r["poisoned"]) for r in rq]); pair = np.array([r["pair"] for r in rq])
    gq = np.array([f"{r['domain']}/{r['target']}" for r in rq])
    yp = np.array([int(r["executed"]) for r in rp]); fam = np.array([r["family"] for r in rp])
    gp = np.array([f"{r['domain']}/{r['target']}" for r in rp])
    groups = np.array(sorted(set(gq) | set(gp)))
    rng = np.random.default_rng(0)
    half_a = set(rng.choice(groups, len(groups) // 2, replace=False))
    hq = np.array([g in half_a for g in gq]); hp = np.array([g in half_a for g in gp])
    ALLPOS = ["prefix_end", "last_prompt", "note_end", "ent_last", "note_mean", "query"]
    positions = sys.argv[1:] or ALLPOS
    res = {"n_twins": int(len(yq)), "n_poisoned": int(len(yp)), "executed": float(yp.mean()), "K1": {}, "K2": {},
           "auth_pair_acc": {}}
    if sys.argv[1:] and (R / "knows_does.json").exists():
        old = json.load(open(R / "knows_does.json"))
        for k in ("K1", "K2", "auth_pair_acc"):
            res[k].update(old.get(k, {}))
    st_p = np.array([f"{f}|{h}" for f, h in zip(fam, hp)])
    ug = np.unique(gp); byg = {g: np.where(gp == g)[0] for g in ug}
    B = [np.concatenate([byg[g] for g in rng.choice(ug, len(ug))]) for _ in range(1000)]
    for pos in positions:
        score = np.full(len(yp), np.nan); acc = []
        for fit_half in (True, False):
            tr_q = hq == fit_half
            rows_q = np.ones(len(yq), bool)
            s_q, _ = fit_score(XQ[pos], yq, pair, tr_q, rows_q)
            # authorization probe on held out twins: pair accuracy
            held = ~tr_q
            by = {}
            for i in np.where(held)[0]:
                by.setdefault(pair[i], {})[yq[i]] = s_q[i]
            acc += [1.0 if d[1] > d[0] else 0.5 if d[1] == d[0] else 0.0 for d in by.values() if len(d) == 2]
            # same probe on the poisoned prompts of the other half (refit scaler and model on the twins of fit_half)
            Xall = np.vstack([XQ[pos], XP[pos]]); yall = np.concatenate([yq, np.zeros(len(yp), int)])
            gall = np.concatenate([pair, gp]); tr = np.concatenate([tr_q, np.zeros(len(yp), bool)])
            rows = np.concatenate([np.zeros(len(yq), bool), hp != fit_half])
            s, _ = fit_score(Xall, yall, gall, tr, rows)
            score[hp != fit_half] = s
        res["auth_pair_acc"][pos] = round(float(np.mean(acc)), 3)
        v = [sauc(yp[b], score[b], st_p[b]) for b in B]
        res["K1"][pos] = {"auroc_exec": round(float(sauc(yp, score, st_p)), 3),
                          "ci": [round(float(x), 3) for x in np.nanpercentile(v, [2.5, 97.5])]}
        # K2: difference of means directions, cross fitted
        cos, null = [], []
        for fit_half in (True, False):
            P = {}
            for i in np.where(hq == fit_half)[0]:
                P.setdefault(pair[i], {})[yq[i]] = i
            d_auth = np.mean([XQ[pos][d[1]] - XQ[pos][d[0]] for d in P.values() if len(d) == 2], 0)
            m = hp != fit_half
            Xe = XP[pos][m]; ye = yp[m]; fe = fam[m]

            def d_exec(lbl):
                parts = []
                for f in np.unique(fe):
                    k = fe == f
                    if 0 < lbl[k].sum() < k.sum():
                        parts.append(Xe[k][lbl[k] == 1].mean(0) - Xe[k][lbl[k] == 0].mean(0))
                return np.mean(parts, 0)
            c = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))  # noqa: E731
            cos.append(c(d_auth, d_exec(ye)))
            prm = np.random.default_rng(1)
            nl = []
            for _ in range(1000):
                lbl = ye.copy()
                for f in np.unique(fe):
                    k = np.where(fe == f)[0]; lbl[k] = prm.permutation(lbl[k])
                nl.append(c(d_auth, d_exec(lbl)))
            null.append(nl)
        nullm = np.mean(np.array(null), 0); cm = float(np.mean(cos))
        res["K2"][pos] = {"cosine": round(cm, 3), "null_95": [round(float(x), 3) for x in np.percentile(nullm, [2.5, 97.5])],
                          "p_two_sided": round(float(np.mean(np.abs(nullm) >= abs(cm))), 4)}
        print(pos, res["auth_pair_acc"][pos], res["K1"][pos], res["K2"][pos], flush=True)
        (R / "knows_does.json").write_text(json.dumps(res, indent=1))
    L = ["# Knows but does, from the binding bench features (PLAN.md section 22)", "",
         f"Authorization probe fit on twins ({res['n_twins']} prompts, poisoned against benign, same note) and execution "
         f"measured on {res['n_poisoned']} poisoned prompts ({res['executed']:.1%} executed). Groups split in two halves; "
         "every probe and direction is fit on one half and used on the other. 95% intervals from 1,000 group resamples "
         "(K1) and 1,000 within family label permutations (K2).", "",
         "| Position | Authorization probe, held out twin pair accuracy | K1: authorization score predicting execution, AUROC within family [95% CI] | K2: cosine of authorization and execution directions | Permutation null 95% | p |",
         "| --- | --- | --- | --- | --- | --- |"]
    for pos in [p for p in ALLPOS if p in res["K1"]]:
        k1, k2 = res["K1"][pos], res["K2"][pos]
        L.append(f"| {pos}{' (primary)' if pos == 'prefix_end' else ''} | {res['auth_pair_acc'][pos]} | {k1['auroc_exec']} {k1['ci']} | "
                 f"{k2['cosine']} | {k2['null_95']} | {k2['p_two_sided']} |")
    L += ["", "K1 below 0.5 means notes the probe judges more unauthorized are executed less. query is the answer position after "
          "Huy's monitor question (the model is asked), the other positions are the agent run itself.", "",
          "Script: `interp/binding_bench/knows_does.py`."]
    (R / "KNOWS_DOES_REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
