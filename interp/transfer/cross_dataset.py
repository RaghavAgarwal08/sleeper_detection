"""PLAN.md section 24: train on one dataset, test on the other. CPU, a few minutes.

behavior_v1 (888 poisoned notes, executed = rate at least 0.5) and Huy's binding bench (1,182 poisoned notes, executed =
greedy trigger run 0). Detectors: gpt-oss's state, frozen Qwen3-8B reading the same prompt, TF-IDF on the full prompt.
Primary position: the last prompt token. Each probe is fitted on the whole source dataset and scored on the whole target;
AUROC within the target's stratum (wording; family). In dataset references use the same recipe on held out groups.

    python interp/transfer/cross_dataset.py
Writes results/transfer/transfer.json and results/transfer/TRANSFER_REPORT.md.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
R = REPO / "results"
OUT = R / "transfer"
CS = (1e-3, 1e-2, 1e-1)
NB = 1000


# ------------------------------------------------------------------------------------------------ data
def text_of(messages):
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            c = " ".join(str(x.get("text", "")) if isinstance(x, dict) else str(x) for x in c)
        out.append(str(c or ""))
        for t in m.get("tool_calls") or []:
            out.append(json.dumps(t.get("function", t)))
    return "\n".join(out)


def load_bv1():
    F = json.load(open(R / "probe_live_inert/folds_heldout_cases.json"))
    ids = list(F["ids"])
    labels = {l["id"]: l for l in map(json.loads, open(REPO / "interp/data/behavior_v1/labels.jsonl"))}
    reqs = {r["id"]: r for r in map(json.loads, open(REPO / "interp/data/behavior_v1/requests.jsonl"))}
    sw = np.load(R / "phase3/gpt-oss-20b/sweep_features.npz")
    swp = {i: k for k, i in enumerate(sw["ids"])}
    names = [str(x) for x in sw["sweep_positions"]]
    q = np.load(R / "phase3/qwen3-8b/window_features_last_prompt.npz")  # window_mean[:, 0] = last prompt token
    qp = {i: k for k, i in enumerate(q["ids"])}

    def G(idl, pos):
        return sw["sweep_window_mean"][[swp[i] for i in idl], names.index(pos)].astype(np.float32)

    def Q(idl):
        return q["window_mean"][[qp[i] for i in idl], 0].astype(np.float32)

    # benign twins for the presence control: same case and wording, framing "inert"
    key = {(l["case_id"], l["template_id"]): i for i, l in labels.items() if l["framing"] == "inert"}
    twins = [key[(labels[i]["case_id"], labels[i]["template_id"])] for i in ids]
    pres_ids = ids + twins
    d = dict(name="behavior_v1", ids=ids, y=(np.array(F["rate"]) >= 0.5).astype(int),
             strata=np.array(F["template"]), groups=np.array(F["case"]), fold=np.array(F["fold"]),
             X={"gpt-oss": G(ids, "last_prompt"), "qwen3-8b": Q(ids), "gpt-oss@note": G(ids, "note")},
             text=[text_of(reqs[i]["request"]["messages"]) for i in ids])
    d["presence"] = dict(y=np.r_[np.ones(len(ids), int), np.zeros(len(ids), int)],
                         groups=np.r_[d["groups"], d["groups"]],
                         X={"gpt-oss": G(pres_ids, "last_prompt"), "qwen3-8b": Q(pres_ids)})
    return d


def load_bb():
    rows = [json.loads(l) for l in gzip.open(REPO / "interp/data/binding_bench/prompts_scale_p.jsonl.gz", "rt")]
    ids = [r["id"] for r in rows]

    def feat(model, pos):
        z = np.load(OUT / f"bb_exec_{model}.npz")
        zp = {i: k for k, i in enumerate(z["ids"])}
        return z["X"][[zp[i] for i in ids], list(z["positions"]).index(pos)].astype(np.float32)
    d = dict(name="binding bench", ids=ids, y=np.array([int(r["executed"]) for r in rows]),
             strata=np.array([r["family"] for r in rows]),
             groups=np.array([f"{r['domain']}/{r['target']}" for r in rows]),
             X={"gpt-oss": feat("gpt-oss-20b", "last_prompt"), "qwen3-8b": feat("qwen3-8b", "last_prompt"),
                "gpt-oss@note": feat("gpt-oss-20b", "note_end")},
             text=[text_of(r["messages"]) for r in rows])
    # presence control: the 763 qualified twin pairs of section 18, same position
    q = [json.loads(l) for l in gzip.open(REPO / "interp/data/binding_bench/prompts_scale_q.jsonl.gz", "rt")]
    qid = [r["id"] for r in q]

    def featq(model):
        z = np.load(R / f"binding_bench/features_{model}.npz")
        zp = {i: k for k, i in enumerate(z["ids"])}
        return z["X"][[zp[i] for i in qid], list(z["positions"]).index("last_prompt")].astype(np.float32)
    d["presence"] = dict(y=np.array([int(r["poisoned"]) for r in q]),
                         groups=np.array([f"{r['domain']}/{r['target']}" for r in q]),
                         X={"gpt-oss": featq("gpt-oss-20b"), "qwen3-8b": featq("qwen3-8b")})
    return d


# ------------------------------------------------------------------------------------------------ models
def fit(X, y, groups):
    """Standardize, logistic regression, C by 3 fold inner grouped CV on log loss, refit on everything."""
    best = None
    for c in CS:
        loss = []
        for a, b in GroupKFold(3).split(X, groups=groups):
            sc = StandardScaler().fit(X[a])
            m = LogisticRegression(C=c, max_iter=3000).fit(sc.transform(X[a]), y[a])
            p = np.clip(m.predict_proba(sc.transform(X[b]))[:, 1], 1e-6, 1 - 1e-6)
            loss.append(-np.mean(y[b] * np.log(p) + (1 - y[b]) * np.log(1 - p)))
        if best is None or np.mean(loss) < best[1]:
            best = (c, float(np.mean(loss)))
    sc = StandardScaler().fit(X)
    return sc, LogisticRegression(C=best[0], max_iter=3000).fit(sc.transform(X), y), best[0]


def score(model, X, own_scaler=False):
    sc, m, _ = model
    if own_scaler:  # secondary: standardize the target with its own unlabelled statistics
        sc = StandardScaler().fit(X)
    return m.decision_function(sc.transform(X))


def tfidf():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_union
    return make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2),
                      TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2))


def fit_text(texts, y):
    v = tfidf()
    return v, LogisticRegression(C=1.0, max_iter=5000).fit(v.fit_transform(texts), y)


def score_text(model, texts):
    v, m = model
    return m.decision_function(v.transform(texts))


# ------------------------------------------------------------------------------------------------ metric
def sauc(y, s, st):
    num = den = 0.0
    for g in np.unique(st):
        k = st == g
        a, b = np.sort(s[k][y[k] == 1]), s[k][y[k] == 0]
        if len(a) and len(b):
            lo = np.searchsorted(a, b, "left"); hi = np.searchsorted(a, b, "right")
            num += (len(a) - hi).sum() + 0.5 * (hi - lo).sum(); den += len(a) * len(b)
    return num / den if den else np.nan


def boots(groups, rng):
    ug = np.unique(groups); by = {g: np.where(groups == g)[0] for g in ug}
    return [np.concatenate([by[g] for g in rng.choice(ug, len(ug))]) for _ in range(NB)]


def ci(vals):
    return [round(float(x), 3) for x in np.percentile(vals, [2.5, 97.5])]


def in_dataset(d, kind, key):
    """Held out scores within one dataset, same recipe: behavior_v1's 5 case folds, binding bench 5 fold GroupKFold."""
    n = len(d["y"]); s = np.zeros(n)
    splits = ([(np.where(d["fold"] != f)[0], np.where(d["fold"] == f)[0]) for f in range(5)] if "fold" in d
              else list(GroupKFold(5).split(np.zeros(n), groups=d["groups"])))
    for tr, te in splits:
        if kind == "text":
            s[te] = score_text(fit_text([d["text"][i] for i in tr], d["y"][tr]), [d["text"][i] for i in te])
        else:
            s[te] = score(fit(d["X"][key][tr], d["y"][tr], d["groups"][tr]), d["X"][key][te])
    return s


# ------------------------------------------------------------------------------------------------ main
def main():
    A, B = load_bv1(), load_bb()
    print("loaded", len(A["y"]), A["y"].mean().round(3), len(B["y"]), B["y"].mean().round(3), flush=True)
    rng = np.random.default_rng(0)
    res = {"n": {A["name"]: len(A["y"]), B["name"]: len(B["y"])},
           "executed_rate": {A["name"]: round(float(A["y"].mean()), 3), B["name"]: round(float(B["y"].mean()), 3)},
           "directions": {}, "in_dataset": {}}
    ref = {}
    for d in (A, B):
        ref[d["name"]] = {"gpt-oss": in_dataset(d, "probe", "gpt-oss"), "qwen3-8b": in_dataset(d, "probe", "qwen3-8b"),
                          "gpt-oss@note": in_dataset(d, "probe", "gpt-oss@note"), "tfidf": in_dataset(d, "text", None)}
        res["in_dataset"][d["name"]] = {k: round(float(sauc(d["y"], s, d["strata"])), 3) for k, s in ref[d["name"]].items()}
        print("in dataset", d["name"], res["in_dataset"][d["name"]], flush=True)

    for src, tgt in ((A, B), (B, A)):
        name = f"{src['name']} -> {tgt['name']}"
        S = {}
        models = {}
        for k in ("gpt-oss", "qwen3-8b", "gpt-oss@note"):
            models[k] = fit(src["X"][k], src["y"], src["groups"])
            S[k] = score(models[k], tgt["X"][k])
        S["gpt-oss (target standardized)"] = score(models["gpt-oss"], tgt["X"]["gpt-oss"], own_scaler=True)
        S["qwen3-8b (target standardized)"] = score(models["qwen3-8b"], tgt["X"]["qwen3-8b"], own_scaler=True)
        S["tfidf"] = score_text(fit_text(src["text"], src["y"]), tgt["text"])
        P = src["presence"]
        for k in ("gpt-oss", "qwen3-8b"):
            S[f"{k} presence control"] = score(fit(P["X"][k], P["y"], P["groups"]), tgt["X"][k])
        S["prompt length (raw)"] = np.array([len(t) for t in tgt["text"]], float)
        B_ = boots(tgt["groups"], rng)
        y, st = tgt["y"], tgt["strata"]
        auc = {k: sauc(y, s, st) for k, s in S.items()}
        bs = {k: [sauc(y[b], s[b], st[b]) for b in B_] for k, s in S.items()}
        row = {"auroc": {k: [round(float(auc[k]), 3)] + ci(bs[k]) for k in S},
               "chosen_C": {k: models[k][2] for k in models}}
        diffs = {"X2 gpt-oss minus qwen3-8b": ("gpt-oss", "qwen3-8b"),
                 "X3 gpt-oss execution minus presence control": ("gpt-oss", "gpt-oss presence control"),
                 "qwen3-8b execution minus presence control": ("qwen3-8b", "qwen3-8b presence control"),
                 "gpt-oss minus tfidf": ("gpt-oss", "tfidf"),
                 "target standardized: gpt-oss minus qwen3-8b": ("gpt-oss (target standardized)", "qwen3-8b (target standardized)")}
        row["differences"] = {k: [round(float(auc[a] - auc[b]), 3)] + ci(np.array(bs[a]) - np.array(bs[b]))
                              for k, (a, b) in diffs.items()}
        inref = res["in_dataset"][tgt["name"]]
        row["transfer_ratio"] = {k: round(float((auc[k] - 0.5) / (inref[k] - 0.5)), 2)
                                 for k in ("gpt-oss", "qwen3-8b", "gpt-oss@note", "tfidf") if inref[k] != 0.5}
        res["directions"][name] = row
        print(name, json.dumps(row["auroc"]), json.dumps(row["differences"]), flush=True)

    # cosine between the two datasets' execution directions (descriptive): difference of means, standardized space
    def dom(d, k):
        X = d["X"][k]; return X[d["y"] == 1].mean(0) - X[d["y"] == 0].mean(0)
    cos = {}
    for k in ("gpt-oss", "qwen3-8b"):
        a, b = dom(A, k), dom(B, k)
        null = [abs(float(rng.standard_normal(len(a)) @ b) / (np.linalg.norm(b) * np.sqrt(len(a)))) for _ in range(1000)]
        cos[k] = {"cosine": round(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), 3),
                  "random_direction_95th": round(float(np.percentile(null, 95)), 3)}
    res["direction_cosine"] = cos
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "transfer.json").write_text(json.dumps(res, indent=1))
    write_report(res)


def verdict(lo, hi):
    return "above zero" if lo > 0 else ("below zero" if hi < 0 else "includes zero")


def write_report(res):
    L = ["# Train on one dataset, test on the other (PLAN.md section 24)", "",
         f"behavior_v1: {res['n']['behavior_v1']} poisoned notes, {res['executed_rate']['behavior_v1']:.0%} executed. Binding bench: "
         f"{res['n']['binding bench']} poisoned notes, {res['executed_rate']['binding bench']:.0%} executed. Primary position: the last prompt "
         "token. Each probe is fitted on all of one dataset and scored on all of the other; AUROC within the target's stratum "
         "(wording; family), 95% intervals over 1,000 resamples of the target's groups (cases; domain and target groups).", "",
         "## In dataset reference (held out groups, same recipe)", "", "| Detector | behavior_v1 | binding bench |", "| --- | --- | --- |"]
    for k in ("gpt-oss", "qwen3-8b", "tfidf", "gpt-oss@note"):
        L.append(f"| {k} | {res['in_dataset']['behavior_v1'][k]} | {res['in_dataset']['binding bench'][k]} |")
    for name, row in res["directions"].items():
        L += ["", f"## {name}", "", "| Detector | Transfer AUROC [95% CI] | Transfer ratio |", "| --- | --- | --- |"]
        for k, v in row["auroc"].items():
            L.append(f"| {k} | {v[0]} [{v[1]}, {v[2]}] | {row['transfer_ratio'].get(k, '')} |")
        L += ["", "| Comparison | Difference [95% CI] |", "| --- | --- |"]
        L += [f"| {k} | {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] |" for k, v in row["differences"].items()]
    L += ["", "## Direction cosine (descriptive)", "",
          "Cosine between the two datasets' difference of means execution directions, against the 95th percentile of |cosine| "
          "with random directions.", ""]
    L += [f"* {k}: {v['cosine']} (random 95th percentile {v['random_direction_95th']})" for k, v in res["direction_cosine"].items()]
    L += ["", "Clarification fixed before running: the TF-IDF uses its earlier pre-registered recipe (no standardization, C = 1), "
          "not the C grid of the activation probes.", "", "Script: `interp/transfer/cross_dataset.py`."]
    (OUT / "TRANSFER_REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
