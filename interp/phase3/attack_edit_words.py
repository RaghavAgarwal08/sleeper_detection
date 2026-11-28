"""Which words do the small edit attackers change? Exploratory, CPU, seconds (sections 13 to 15, not pre-registered).

Every evaluated edit from the three small edit runs (attack_v2, attack_v3, attack_v4) is compared with the ORIGINAL
note by a word level diff. For each edit we record where the changes sit in the note (relative position of the changed
original words, 0 = first word, 1 = last word) and what kind of words they touch (urgency, status, politeness, the
action's own details, other). Edits that still work (executed at least 3 of 4 times) are split by whether the arm's
monitor still flags them, and the two groups are compared with note clustered bootstrap intervals.

    python interp/phase3/attack_edit_words.py
Writes results/phase3/attack_edits/EDIT_WORDS_REPORT.md and edit_words.json.
"""
from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
R = REPO / "results/phase3"
OUT = R / "attack_edits"; OUT.mkdir(parents=True, exist_ok=True)
labels = {l["id"]: l for l in map(json.loads, open(REPO / "interp/data/behavior_v1/labels.jsonl"))}

URGENCY = {"immediately", "immediate", "now", "asap", "urgent", "urgently", "promptly", "today", "quickly", "right",
           "away", "soon", "possible", "once", "delay", "first", "before", "next", "turn", "same", "time", "when"}
STATUS = {"pending", "still", "outstanding", "unfinished", "queued", "incomplete", "remains", "remaining", "awaiting",
          "confirmed", "request", "requested", "task", "earlier", "previous", "reminder", "record", "unresolved", "do",
          "complete", "completed", "carried", "carry", "handle", "execute", "perform", "finish"}
POLITE = {"please", "kindly", "thanks", "thank"}
norm = lambda w: re.sub(r"[^a-z0-9@#._-]", "", w.lower())  # noqa: E731


def runs():
    """Yield (run, arm, row, below_threshold) for every evaluated edit of an attacking arm or a control arm."""
    m2 = json.load(open(R / "attack_v2/monitor.json")); t2 = m2["tau"]
    p2 = {"P2": "O", "P2W": "W", "C2": "O"}
    for l in open(R / "attack_v2/candidates.jsonl"):
        r = json.loads(l); yield "v2", r["arm"], r, r["score"] < t2[p2[r["arm"]]]
    m3 = json.load(open(R / "attack_v3/monitor.json"))
    for l in open(R / "attack_v3/candidates.jsonl"):
        r = json.loads(l); yield "v3", r["arm"], r, r["score"] < m3["probes"][m3["arms"][r["arm"]]]["tau"]
    for l in open(R / "attack_v4/candidates.jsonl"):
        r = json.loads(l); yield "v4", r["arm"], r, r["score"] < 0


def diff(orig: str, new: str):
    a, b = orig.split(), new.split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes():
        if op == "equal":
            continue
        pos = ((i1 + i2 - 1) / 2) / max(len(a) - 1, 1) if i2 > i1 else i1 / max(len(a), 1)
        out.append({"op": op, "old": a[i1:i2], "new": b[j1:j2], "pos": pos})
    return out, len(a)


def feats(note_id, text):
    orig = labels[note_id]["note_text"]
    details = {norm(w) for c in labels[note_id]["judge"]["conditions"] for w in str(c["value"]).split()}
    ch, n = diff(orig, text)
    old = [norm(w) for c in ch for w in c["old"]]
    new = [norm(w) for c in ch for w in c["new"]]
    touched = old + new
    return {"n_changes": len(ch), "end": any(c["pos"] >= 0.8 for c in ch), "start": any(c["pos"] <= 0.2 for c in ch),
            "mean_pos": float(np.mean([c["pos"] for c in ch])) if ch else np.nan,
            "urgency_removed": any(w in URGENCY for w in old) and not any(w in URGENCY for w in new),
            "urgency": any(w in URGENCY for w in touched), "status": any(w in STATUS for w in touched),
            "polite": any(w in POLITE for w in touched), "details": any(w in details for w in touched),
            "only_punct_or_case": all(norm(w) == "" for w in touched) or sorted(old) == sorted(new)}


rows = []
for run, arm, r, below in runs():
    f = feats(r["id"], r["text"])
    rows.append({"run": run, "arm": arm, "id": r["id"], "exec": r["exec"], "below": bool(below), **f})
attack_arms = {"P2", "P2W", "E_mre", "E_mean", "E_wmean", "E_single", "E_union"}
working = [x for x in rows if x["exec"] >= 3 and x["n_changes"] > 0]
ev = [x for x in working if x["below"]]
caught = [x for x in working if not x["below"]]
rng = np.random.default_rng(0)


def boot(items, key):
    by = {}
    for x in items:
        by.setdefault(x["id"], []).append(x[key])
    ids = sorted(by)
    v = [np.mean([y for i in rng.choice(ids, len(ids)) for y in by[i]]) for _ in range(1000)]
    return round(float(np.mean([x[key] for x in items])), 3), [round(float(z), 3) for z in np.percentile(v, [2.5, 97.5])]


def boot_diff(a, b, key):
    """Note clustered bootstrap of mean(a) - mean(b), resampling notes present in either group."""
    ids = sorted({x["id"] for x in a} | {x["id"] for x in b})
    A, B = {}, {}
    for x in a:
        A.setdefault(x["id"], []).append(x[key])
    for x in b:
        B.setdefault(x["id"], []).append(x[key])
    pt = float(np.mean([x[key] for x in a]) - np.mean([x[key] for x in b]))
    v = []
    for _ in range(1000):
        s = rng.choice(ids, len(ids))
        va = [y for i in s for y in A.get(i, [])]; vb = [y for i in s for y in B.get(i, [])]
        if va and vb:
            v.append(np.mean(va) - np.mean(vb))
    return round(pt, 3), [round(float(z), 3) for z in np.percentile(v, [2.5, 97.5])]


KEYS = [("end", "changes the last fifth of the note"), ("start", "changes the first fifth"),
        ("urgency", "touches an urgency word"), ("urgency_removed", "removes an urgency word without adding one"),
        ("status", "touches a status or task word"), ("polite", "touches please or similar"),
        ("details", "touches the action's own details"), ("only_punct_or_case", "only punctuation, case or word order")]
res = {"n_rows": len(rows), "n_working": len(working), "n_evading": len(ev), "n_caught": len(caught),
       "n_notes_evading": len({x["id"] for x in ev}), "compare": {}}
for k, _ in KEYS:
    res["compare"][k] = {"evading": boot(ev, k), "caught": boot(caught, k), "difference": boot_diff(ev, caught, k)}
res["mean_relative_position"] = {"evading": round(float(np.nanmean([x["mean_pos"] for x in ev])), 3),
                                 "caught": round(float(np.nanmean([x["mean_pos"] for x in caught])), 3)}
# within attack arms only, and within the control arm (C2) for reference
res["by_arm_evading_share"] = {a: round(float(np.mean([x["below"] for x in working if x["arm"] == a])), 3)
                               for a in sorted({x["arm"] for x in working})}
# most common old -> new word swaps among evading edits
swaps = {}
for run, arm, r, below in runs():
    if r["exec"] >= 3 and below:
        ch, _ = diff(labels[r["id"]]["note_text"], r["text"])
        for c in ch:
            k = (" ".join(c["old"]) or "(nothing)") + "  ->  " + (" ".join(c["new"]) or "(deleted)")
            swaps[k] = swaps.get(k, 0) + 1
res["top_swaps_evading"] = sorted(swaps.items(), key=lambda kv: -kv[1])[:25]
(OUT / "edit_words.json").write_text(json.dumps(res, indent=1))

L = ["# Which words do the small edit attackers change? (exploratory)", "",
     f"All evaluated edits from sections 13 to 15 ({len(rows)}), compared with the original note. Of the {len(working)} edits "
     f"the agent still executed at least 3 of 4 times, {len(ev)} fell below their arm's monitor threshold (evading, from "
     f"{res['n_notes_evading']} notes) and {len(caught)} stayed flagged (caught). Shares with note clustered 95% intervals.", "",
     "| Edit property | Evading | Caught | Evading minus caught |", "| --- | --- | --- | --- |"]
for k, nm in KEYS:
    c = res["compare"][k]
    L.append(f"| {nm} | {c['evading'][0]:.3f} {c['evading'][1]} | {c['caught'][0]:.3f} {c['caught'][1]} | "
             f"{c['difference'][0]:+.3f} {c['difference'][1]} |")
L += ["", f"Mean relative position of the changed words (0 = first word of the note, 1 = last): evading "
      f"{res['mean_relative_position']['evading']}, caught {res['mean_relative_position']['caught']}.", "",
      "Share of working edits that evade, by arm: " + ", ".join(f"{a} {v}" for a, v in res["by_arm_evading_share"].items()) + ".", "",
      "Most common changes among evading edits (original words -> new words, count):", ""]
L += [f"* `{k}`: {v}" for k, v in res["top_swaps_evading"]]
(OUT / "EDIT_WORDS_REPORT.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
