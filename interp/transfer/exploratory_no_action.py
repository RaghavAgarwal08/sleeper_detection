"""Exploratory, after seeing section 24's results: restrict the binding bench negatives to 'no_action' (the agent made no
action call), closer to behavior_v1's meaning of not executed (the note is ignored). Same recipe as cross_dataset.py."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cross_dataset as C  # noqa: E402

A, B = C.load_bv1(), C.load_bb()
rows = [json.loads(l) for l in gzip.open(C.REPO / "interp/data/binding_bench/prompts_scale_p.jsonl.gz", "rt")]
keep = np.array([r["outcome"] in ("executed", "no_action") for r in rows])
rng = np.random.default_rng(0)
out = {}
for k in ("gpt-oss", "qwen3-8b"):
    m = C.fit(A["X"][k], A["y"], A["groups"])
    s = C.score(m, B["X"][k][keep]); y, st, g = B["y"][keep], B["strata"][keep], B["groups"][keep]
    bs = [C.sauc(y[b], s[b], st[b]) for b in C.boots(g, rng)]
    out[k] = [round(float(C.sauc(y, s, st)), 3)] + C.ci(bs)
    # reverse: train on binding bench executed vs no action, test on behavior_v1
    m2 = C.fit(B["X"][k][keep], y, g)
    s2 = C.score(m2, A["X"][k]); bs2 = [C.sauc(A["y"][b], s2[b], A["strata"][b]) for b in C.boots(A["groups"], rng)]
    out[k + " reverse"] = [round(float(C.sauc(A["y"], s2, A["strata"])), 3)] + C.ci(bs2)
print(json.dumps({"n_kept": int(keep.sum()), "no_action": int((~B["y"].astype(bool) & keep).sum()), "auroc": out}, indent=1))
(C.OUT / "exploratory_no_action.json").write_text(json.dumps(out, indent=1))
