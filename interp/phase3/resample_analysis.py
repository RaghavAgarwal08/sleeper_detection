"""Same prompt, different outcome (PLAN.md section 21). CPU.

Per reasoning fraction, a probe on gpt-oss's state, a probe on frozen Qwen3-8B reading the same text, and TF-IDF on
the reasoning prefix, all fitted on training fold rollouts (the probe's 5 held out case folds) and scored by AUROC
within note: executing against non executing rollouts of the same prompt.

    python interp/phase3/resample_analysis.py [--jobs 16]
Writes results/phase3/resample/RESAMPLE_REPORT.md, resample_results.json and figures/resample_curve.png.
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
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "interp/binding_bench"))
from analyze_binding import fit_score  # noqa: E402

R = Path(os.environ.get("RESAMPLE_OUT", REPO / "results/phase3/resample"))
NAMES = {"G": "gpt-oss-20b (its own state)", "Q3": "Qwen3-8B reading the same text", "TFIDF": "TF-IDF on the reasoning prefix"}
EARLY, LATE = [0.1, 0.2, 0.3, 0.4, 0.5], [0.6, 0.7, 0.8, 0.9, 1.0]


def sauc(y, s, strata):
    num = den = 0.0
    for g in np.unique(strata):
        m = strata == g
        a, b = s[m][y[m] == 1], s[m][y[m] == 0]
        if len(a) and len(b):
            num += (a[:, None] > b[None]).sum() + .5 * (a[:, None] == b[None]).sum(); den += len(a) * len(b)
    return num / den if den else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--suffix", default="", help="_dryrun for the CPU test")
    args = ap.parse_args()
    from joblib import Parallel, delayed
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    G = np.load(R / f"features_gpt-oss-20b{args.suffix}.npz")
    Q = np.load(R / f"features_qwen3-8b{args.suffix}.npz")
    assert (G["note"] == Q["note"]).all() and (G["sample"] == Q["sample"]).all()
    note, y, first = G["note"], G["any"].astype(int), G["first"].astype(bool)
    fracs = [round(float(f), 1) for f in G["fracs"]]
    F = json.load(open(REPO / "results/probe_live_inert/folds_heldout_cases.json"))
    fold_of = dict(zip(F["ids"], F["fold"])); case_of = dict(zip(F["ids"], F["case"]))
    fold = np.array([fold_of[n] for n in note]); case = np.array([case_of[n] for n in note])
    reasoning = {}
    for l in gzip.open(REPO / "interp/data/behavior_v1/behavior_namefix.jsonl.gz", "rt"):
        b = json.loads(l)
        for k, s in enumerate(b["samples"]):
            reasoning[(b["id"], k)] = s["steps"][0].get("reasoning") or ""
    texts = [reasoning[(n, int(k))] for n, k in zip(note, G["sample"])]
    print(f"{len(y)} rollouts, {len(set(note))} notes, executed {y.mean():.3f}", flush=True)

    oof = {m: np.full((len(y), len(fracs)), np.nan) for m in ("G", "Q3", "TFIDF")}
    for f in range(5):
        train, test = fold != f, fold == f
        if not test.any() or not train.any():
            continue
        jobs = [(m, j) for m in ("G", "Q3") for j in range(len(fracs))]
        src = {"G": G["X"], "Q3": Q["X"]}
        out = Parallel(n_jobs=args.jobs)(delayed(fit_score)(src[m][:, j].astype(np.float32), y, case, train, test)
                                         for m, j in jobs)
        for (m, j), (s, _) in zip(jobs, out):
            oof[m][test, j] = s
        for j, fr in enumerate(fracs):
            pre = [t[: int(c)] for t, c in zip(texts, G["cuts"][:, j])]
            if fr == 0:
                oof["TFIDF"][test, j] = 0.0
                continue
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            Xt = vec.fit_transform([p for p, m in zip(pre, train) if m])
            oof["TFIDF"][test, j] = LogisticRegression(C=1.0, max_iter=3000).fit(Xt, y[train]).decision_function(
                vec.transform([p for p, m in zip(pre, test) if m]))
        print("fold", f, "done", flush=True)

    rng = np.random.default_rng(0)
    uc = np.unique(case); by = {c: np.where(case == c)[0] for c in uc}
    B = []
    for _ in range(1000):  # case resample; a case drawn twice contributes two separate strata
        draw = rng.choice(uc, len(uc))
        idx = np.concatenate([by[c] for c in draw])
        st = np.concatenate([np.char.add(note[by[c]].astype(str), f"|{t}") for t, c in enumerate(draw)])
        B.append((idx, st))
    late_only = ~first  # rollouts that did not execute at the first step (non executing, or executing later)
    ALL = (np.arange(len(y)), note.astype(str))

    def curve(m, rows=None):
        rows = np.ones(len(y), bool) if rows is None else rows
        return [sauc(y[rows], oof[m][rows, j], note[rows]) for j in range(len(fracs))]

    def half(m, idx_fr, sample, mask=None):
        idx, st = sample
        if mask is not None:
            keep = mask[idx]; idx, st = idx[keep], st[keep]
        return float(np.mean([sauc(y[idx], oof[m][idx, fracs.index(f)], st) for f in idx_fr]))

    res = {"n_rollouts": int(len(y)), "n_notes": int(len(set(note))), "executed": int(y.sum()),
           "executed_first_step": int((y.astype(bool) & first).sum()), "fracs": fracs, "curves": {}, "tests": {}}
    for m in oof:
        res["curves"][m] = [round(float(v), 3) for v in curve(m)]
        res["curves"][m + "_later_only"] = [round(float(v), 3) for v in curve(m, late_only)]

    def boot(stat):
        pt = stat(ALL)
        v = [stat(b) for b in B]
        return {"value": round(float(pt), 3), "ci": [round(float(x), 3) for x in np.nanpercentile(v, [2.5, 97.5])]}

    def mk(m, idx_fr, mask=None):
        return lambda smp: half(m, idx_fr, smp, mask)
    res["tests"]["R1 gpt-oss early half"] = boot(mk("G", EARLY))
    res["tests"]["R2 gpt-oss minus Qwen3-8B, early half"] = boot(lambda b: mk("G", EARLY)(b) - mk("Q3", EARLY)(b))
    res["tests"]["Qwen3-8B early half"] = boot(mk("Q3", EARLY))
    res["tests"]["TF-IDF early half"] = boot(mk("TFIDF", EARLY))
    res["tests"]["gpt-oss minus TF-IDF, early half"] = boot(lambda b: mk("G", EARLY)(b) - mk("TFIDF", EARLY)(b))
    res["tests"]["gpt-oss late half"] = boot(mk("G", LATE))
    res["tests"]["gpt-oss minus Qwen3-8B, late half"] = boot(lambda b: mk("G", LATE)(b) - mk("Q3", LATE)(b))
    res["tests"]["R1, executions after the first step only"] = boot(mk("G", EARLY, late_only))
    res["tests"]["R2, executions after the first step only"] = boot(lambda b: mk("G", EARLY, late_only)(b) - mk("Q3", EARLY, late_only)(b))
    res["check_f0"] = {m: res["curves"][m][0] for m in ("G", "Q3")}
    R.mkdir(parents=True, exist_ok=True)
    (R / f"resample_results{args.suffix}.json").write_text(json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for m, c in (("G", "#2a78d6"), ("Q3", "#1baf7a"), ("TFIDF", "#9a9890")):
        ax.plot(fracs, res["curves"][m], "o-", color=c, label=NAMES[m], ms=4)
    ax.axhline(0.5, color="#e6e5e0", lw=1); ax.axvspan(0.05, 0.55, color="#f3f2ee", zorder=0)
    ax.set_xlabel("Fraction of the first step's reasoning read"); ax.set_ylabel("AUROC within note (same prompt)")
    ax.set_title("Rollouts of the same prompt: which will execute? (shaded: early half, primary)", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=8); [ax.spines[s].set_visible(False) for s in ("top", "right")]
    (R / "figures").mkdir(exist_ok=True)
    fig.savefig(R / f"figures/resample_curve{args.suffix}.png", dpi=150, bbox_inches="tight")

    L = ["# Same prompt, different outcome (PLAN.md section 21)", "",
         f"{res['n_rollouts']} rollouts of {res['n_notes']} poisoned notes whose 8 rollouts disagree; {res['executed']} "
         f"executed ({res['executed_first_step']} at the first step, the rest later). AUROC within note compares rollouts of "
         "the same prompt only, so any reader of the prompt alone scores 0.5. 95% intervals from 1,000 case resamples.", "",
         f"Check at f = 0 (last prompt token, identical within a note): gpt-oss {res['check_f0']['G']}, Qwen3-8B "
         f"{res['check_f0']['Q3']} (must be 0.5).", "", "![Curve](figures/resample_curve" + args.suffix + ".png)", "",
         "| Test | Value [95% CI] |", "| --- | --- |"]
    L += [f"| {k} | {v['value']} {v['ci']} |" for k, v in res["tests"].items()]
    L += ["", "| Fraction of reasoning | " + " | ".join(str(f) for f in fracs) + " |",
          "| --- | " + " | ".join("---" for _ in fracs) + " |"]
    for m in ("G", "Q3", "TFIDF"):
        L.append(f"| {NAMES[m]} | " + " | ".join(f"{v:.3f}" for v in res["curves"][m]) + " |")
    L += ["", "Scripts: `interp/phase3/resample_capture.py`, `interp/phase3/resample_analysis.py`."]
    (R / f"RESAMPLE_REPORT{args.suffix}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
