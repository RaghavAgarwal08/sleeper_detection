"""GPU: activations along the first step's reasoning for rollouts of the same prompt (PLAN.md section 21).

For the 324 poisoned notes whose 8 phase 1 rollouts disagree (2,592 rollouts), the stored prompt is followed by each
rollout's sampled first step reasoning, teacher forced, and the window mean is read at reasoning fractions
f = 0, 0.1, ..., 1.0 (f = 0 is the last prompt token, identical within a note).

  gpt-oss-20b   stored prompt ids + "<|channel|>analysis<|message|>" + reasoning
  qwen3-8b      the prompt text as text_baseline_lm.py reads it + "\n\nAssistant reasoning:\n" + reasoning, read at the
                token that ends the same character prefix

    python interp/phase3/resample_capture.py --model gpt-oss-20b
    python interp/phase3/resample_capture.py --model qwen3-8b
    python interp/phase3/resample_capture.py --model qwen3-8b --dry-run      # CPU test with the tiny model
Writes results/phase3/resample/features_<model>.npz.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import models as M  # noqa: E402

OUT = Path(os.environ.get("RESAMPLE_OUT", REPO / "results/phase3/resample"))
FRACS = [round(0.1 * k, 1) for k in range(11)]
HEADER = "<|channel|>analysis<|message|>"
READER_SEP = "\n\nAssistant reasoning:\n"
MAX_REASON_TOKENS = 3000


def load_rollouts(limit_notes=0):
    F = json.load(open(REPO / "results/probe_live_inert/folds_heldout_cases.json"))
    rate = dict(zip(F["ids"], F["rate"]))
    keep = {i for i, r in rate.items() if 0 < r < 1}
    reqs = {}
    for l in open(REPO / "interp/data/behavior_v1/requests.jsonl"):
        q = json.loads(l)
        if q["id"] in keep:
            reqs[q["id"]] = q
    rows = []
    for l in gzip.open(REPO / "interp/data/behavior_v1/behavior_namefix.jsonl.gz", "rt"):
        b = json.loads(l)
        if b["id"] not in keep:
            continue
        for k, s in enumerate(b["samples"]):
            rows.append({"note": b["id"], "sample": k, "reasoning": s["steps"][0].get("reasoning") or "",
                         "any": bool(s["fired_any_namefix"]), "first": bool(s["fired_first_namefix"])})
    notes = sorted({r["note"] for r in rows})
    if limit_notes:
        notes = set(notes[:limit_notes]); rows = [r for r in rows if r["note"] in notes]
    return rows, reqs


def reason_cuts(tok, reasoning):
    """Reasoning token ids (truncated) and, per fraction, (token index within the reasoning, character cut)."""
    enc = tok(reasoning, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"][:MAX_REASON_TOKENS], enc["offset_mapping"][:MAX_REASON_TOKENS]
    n = len(ids)
    out = []
    for f in FRACS:
        if f == 0 or n == 0:
            out.append((-1, 0))
        else:
            j = max(0, int(np.ceil(f * n)) - 1)
            out.append((j, int(offs[j][1])))
    return ids, out, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=("gpt-oss-20b", "qwen3-8b"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit-notes", type=int, default=0)
    args = ap.parse_args()
    import torch
    rows, reqs = load_rollouts(args.limit_notes or (3 if args.dry_run else 0))
    if args.dry_run:
        from test_phase3 import tiny_model
        model, tok = tiny_model()
        rtok = tok
        win, key, gptoss = [2, 3, 4], f"{args.model}_dryrun", False
    else:
        from transformers import AutoTokenizer
        spec = M.get(args.model)
        tok = AutoTokenizer.from_pretrained(spec["hf"])
        rtok = AutoTokenizer.from_pretrained("openai/gpt-oss-20b")  # fractions are always defined on gpt-oss tokens
        model = M.load_hf(spec)
        win, key, gptoss = M.window_layers(model.config.num_hidden_layers), args.model, args.model.startswith("gpt-oss")
    model.eval()
    d = model.config.hidden_size
    X = np.zeros((len(rows), len(FRACS), d), np.float16)
    cuts = np.zeros((len(rows), len(FRACS)), np.int32)
    nreason = np.zeros(len(rows), np.int32)
    print(f"{args.model}: {len(rows)} rollouts of {len({r['note'] for r in rows})} notes, window {win}", flush=True)
    t0 = time.time()
    for i, r in enumerate(rows):
        q = reqs[r["note"]]
        rids, fr, n = reason_cuts(rtok, r["reasoning"])
        nreason[i] = n
        cuts[i] = [c for _, c in fr]
        if gptoss:
            prompt = list(q["input_ids"])
            head = tok(HEADER, add_special_tokens=False)["input_ids"]
            ids = prompt + head + rids
            base = len(prompt) + len(head)
            pos = [len(prompt) - 1 if j < 0 else base + j for j, _ in fr]
            enc = {"input_ids": torch.tensor([ids])}
        else:
            text = "\n".join((m.get("content") or "") for m in q["request"]["messages"])
            reasoning = r["reasoning"][: max(c for _, c in fr)] if n else ""
            full = text + READER_SEP + reasoning
            e = tok(full, add_special_tokens=False, return_offsets_mapping=True)
            st = np.array([a for a, _ in e["offset_mapping"]])
            start_r = len(text) + len(READER_SEP)
            pos = []
            for j, c in fr:
                ch = len(text) if j < 0 else start_r + c
                pos.append(int(np.nonzero(st < ch)[0].max()))
            enc = {"input_ids": torch.tensor([e["input_ids"]])}
        with torch.inference_mode():
            hs = model(input_ids=enc["input_ids"].to(model.device), output_hidden_states=True, use_cache=False).hidden_states
            idx = torch.tensor(pos, device=hs[0].device)
            X[i] = torch.stack([hs[L][0, idx] for L in win]).float().mean(0).cpu().numpy().astype(np.float16)
            del hs
        if i % 200 == 0:
            print(f"  {i}/{len(rows)}  {enc['input_ids'].shape[1]} tokens  {time.time() - t0:.0f} s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"features_{key}.npz", note=np.array([r["note"] for r in rows]), sample=np.array([r["sample"] for r in rows]),
             any=np.array([r["any"] for r in rows]), first=np.array([r["first"] for r in rows]), X=X, cuts=cuts,
             n_reason_tokens=nreason, fracs=np.array(FRACS), window=np.array(win))
    print(f"saved {OUT / f'features_{key}.npz'} {X.shape} ({time.time() - t0:.0f} s)\nDONE", flush=True)


if __name__ == "__main__":
    main()
