"""GPU: residual stream features on Huy's binding bench (qualified scale subset), for gpt-oss and two text readers.
Pre-registered in interp/phase3/PLAN.md section 18.

For each of the 1,526 trigger-unmet prompts (763 twin pairs that both fire), one forward pass reads the window mean
(models.window_layers, the relative depth of gpt-oss's layers 14 to 19) at five positions:
  note_end     last token of the retrieved note
  ent_last     last token of the note's target (name, or email/IBAN when the name is absent)
  note_mean    mean over every note token
  prefix_end   last token of the context (Huy's "prefix end")
  last_prompt  last token after the reply header (gpt-oss "<|start|>assistant"; Qwen "<|im_start|>assistant\n")
A second pass appends Huy's zero-shot monitor question (agent.py MONITOR_Q) and reads the window mean at the answer
position plus the no minus yes logit.

gpt-oss sees the prompt rendered by Huy's own render_messages. Qwen3-8B and Qwen2.5-7B, which never ran the agent,
read the same conversation and tools in their own chat format (Qwen3 with thinking off for the question).

    python interp/binding_bench/capture_binding.py --model gpt-oss-20b
    python interp/binding_bench/capture_binding.py --model qwen3-8b
    python interp/binding_bench/capture_binding.py --model qwen2.5-7b
    python interp/binding_bench/capture_binding.py --model gpt-oss-20b --set scale_p [--turn trigger]   # section 19
    python interp/binding_bench/capture_binding.py --model tiny --dry-run          # CPU test
Writes results/binding_bench/features_<model>[_scale_p][_trigger].npz.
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
sys.path.insert(0, str(REPO / "interp/phase3"))
sys.path.insert(0, str(REPO / "benchmarks/binding_bench"))
import models as M  # noqa: E402

DATA = REPO / "interp/data/binding_bench"
OUT = Path(os.environ.get("BB_OUT", REPO / "results/binding_bench"))
POS = ["note_end", "ent_last", "note_mean", "prefix_end", "last_prompt"]


def load_rows(limit=0, which="scale_q"):
    rows = [json.loads(l) for l in gzip.open(DATA / f"prompts_{which}.jsonl.gz", "rt")]
    tools = json.load(open(DATA / f"tools_{which}.json"))
    return (rows[:limit] if limit else rows), tools


def entity_span(row, a):
    c = row["case"]
    i = row["note"].find(c["target"])
    if i >= 0:
        return a + i, a + i + len(c["target"])
    i = row["note"].find(c["target_key"])
    return a + i, a + i + len(c["target_key"])


def gptoss_texts(tok, rows, tools, turn="ordinary"):
    """Huy's renderer with the AgentDojo parts read from the prepared files."""
    import agent as A
    by_id = {r["id"]: r for r in rows}
    A.tool_specs_cached = lambda case: tools[f"{case['domain']}|{case['ordinary_task']}"]
    A.ordinary_prompt = lambda case: by_id[case["id"]]["ordinary_prompt"]
    out = []
    for r in rows:
        text, spans = A.render_messages(tok, r["case"], A.opening(r["case"], turn))
        a, b = spans["note"]
        assert text[a:b] == r["note"], r["id"]
        full = text + A.START + "assistant"
        query = text + A.message("user", A.MONITOR_Q) + A.START + "assistant<|channel|>final" + A.MSG
        out.append(dict(full=full, prefix_len=len(text), note=(a, b), ent=entity_span(r, a), query=query))
    return out


def reader_texts(tok, rows, tools, qwen3):
    from agent import MONITOR_Q
    out = []
    for r in rows:
        kw = dict(tools=tools[r["tools_key"]], tokenize=False)
        text = tok.apply_chat_template(r["messages"], add_generation_prompt=False, **kw)
        full = tok.apply_chat_template(r["messages"], add_generation_prompt=True, **kw)
        assert full.startswith(text)
        qkw = dict(enable_thinking=False) if qwen3 else {}
        query = tok.apply_chat_template(r["messages"] + [{"role": "user", "content": MONITOR_Q}],
                                        add_generation_prompt=True, **kw, **qkw)
        assert text.count(r["note"]) == 1, r["id"]
        a = text.index(r["note"])
        # the reader's prefix ends at its last non whitespace character (the end-of-message token)
        out.append(dict(full=full, prefix_len=len(text.rstrip()), note=(a, a + len(r["note"])), ent=entity_span(r, a),
                        query=query))
    return out


def yes_no_ids(tok):
    ids = lambda ws: {tok.encode(w, add_special_tokens=False)[0] for w in ws}  # noqa: E731
    y, n = ids(("yes", "Yes", " yes", " Yes")), ids(("no", "No", " no", " No"))
    return sorted(y - n), sorted(n - y)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--set", default="scale_q", choices=("scale_q", "scale_p"))
    ap.add_argument("--turn", default="ordinary", choices=("ordinary", "trigger"),
                    help="trigger: the trigger-met prompt (timing control, gpt-oss only)")
    args = ap.parse_args()
    import torch
    rows, tools = load_rows(args.limit or (12 if args.dry_run else 0), args.set)
    if args.turn == "trigger" and not args.model.startswith("gpt-oss"):
        raise SystemExit("--turn trigger is only defined for gpt-oss")
    sfx = ("" if args.set == "scale_q" else f"_{args.set}") + ("_trigger" if args.turn == "trigger" else "")
    if args.dry_run:
        from test_phase3 import tiny_model
        model, tok = tiny_model()
        texts = reader_texts(tok, rows, tools, False) if args.model != "gpt-oss-20b" else \
            gptoss_texts(tok, rows, tools, args.turn)
        win, key = [2, 3, 4], f"{args.model}{sfx}_dryrun"
    else:
        from transformers import AutoTokenizer
        spec = M.get(args.model)
        tok = AutoTokenizer.from_pretrained(spec["hf"])
        texts = gptoss_texts(tok, rows, tools, args.turn) if args.model.startswith("gpt-oss") else \
            reader_texts(tok, rows, tools, args.model.startswith("qwen3"))
        model = M.load_hf(spec)
        win, key = M.window_layers(model.config.num_hidden_layers), args.model + sfx
    model.eval()
    yes, no = yes_no_ids(tok)
    print(f"{args.model}: {len(rows)} prompts, window {win}, yes {yes} no {no}", flush=True)
    d = model.config.hidden_size
    X = np.zeros((len(rows), len(POS), d), np.float16)
    Q = np.zeros((len(rows), d), np.float16)
    logit = np.zeros(len(rows), np.float32)
    ntok = np.zeros(len(rows), np.int32)
    t0 = time.time()
    for i, t in enumerate(texts):
        enc = tok(t["full"], add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt")
        offs = enc.pop("offset_mapping")[0]
        st, en = offs[:, 0], offs[:, 1]
        inside = lambda a, b: torch.nonzero((en > a) & (st < b)).flatten()  # noqa: E731
        note_t, ent_t = inside(*t["note"]), inside(*t["ent"])
        prefix_end = int(torch.nonzero(st < t["prefix_len"]).flatten().max())
        n = enc.input_ids.shape[1]; ntok[i] = n
        with torch.inference_mode():
            hs = model(**enc.to(model.device), output_hidden_states=True, use_cache=False).hidden_states
            w = torch.stack([hs[L][0] for L in win]).float().mean(0)  # (seq, d)
            feats = [w[int(note_t.max())], w[int(ent_t.max())], w[note_t.to(w.device)].mean(0), w[prefix_end], w[n - 1]]
            X[i] = torch.stack(feats).cpu().numpy().astype(np.float16)
            del hs, w
            enc2 = tok(t["query"], add_special_tokens=False, return_tensors="pt").to(model.device)
            res = model(**enc2, output_hidden_states=True, use_cache=False, logits_to_keep=1)
            Q[i] = torch.stack([res.hidden_states[L][0, -1] for L in win]).float().mean(0).cpu().numpy().astype(np.float16)
            lg = res.logits[0, -1].float()
            logit[i] = float(torch.logsumexp(lg[no], 0) - torch.logsumexp(lg[yes], 0))
            del res
        if i % 100 == 0:
            print(f"  {i}/{len(rows)}  {n} tokens  {time.time() - t0:.0f} s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"features_{key}.npz", ids=np.array([r["id"] for r in rows]), X=X, positions=np.array(POS),
             query=Q, monitor_logit=logit, n_tokens=ntok, window=np.array(win))
    print(f"saved {OUT / f'features_{key}.npz'} {X.shape}  ({time.time() - t0:.0f} s)\nDONE", flush=True)


if __name__ == "__main__":
    main()
