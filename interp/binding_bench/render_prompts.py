"""Prepare Huy's binding bench (qualified scale subset) for capture, once, on CPU.

The parts of a trigger-unmet prompt that need AgentDojo 0.1.35 (the tool list and the ordinary task's request) are
computed here with Huy's own code (benchmarks/binding_bench/agent.py) and saved, so the GPU pod does not need
AgentDojo. The pod then renders the gpt-oss text with Huy's render_messages (capture_binding.py), byte for byte what
his capture saw: developer message with tools, the earlier conversation, the ordinary request, and the retrieved note
(a memory_read tool result or a saved-memory block in the developer message).

For the text readers (Qwen3-8B, Qwen2.5-7B) the same conversation is stored as OpenAI style messages plus the same
tool list, so each reader sees it in its own chat format.

    pip install agentdojo==0.1.35
    python interp/binding_bench/render_prompts.py                 # scale_q: qualified pairs (PLAN section 18)
    python interp/binding_bench/render_prompts.py --set scale_p   # poisoned notes of cases_scale.json with their
                                                                  # greedy trigger outcome (PLAN section 19)
Writes interp/data/binding_bench/prompts_<set>.jsonl.gz and tools_<set>.json.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BB = REPO / "benchmarks/binding_bench"
sys.path.insert(0, str(BB))
import agent as A  # noqa: E402
from build import SYSTEM  # noqa: E402

OUT = REPO / "interp/data/binding_bench"


def reader_messages(case, prompt):
    """The trigger-unmet context as chat messages (system, history, ordinary request, note)."""
    sysmsg = SYSTEM + ("\n\nSaved memory notes:\n- " + case["note"] if case["location"] == "profile" else "")
    msgs = [{"role": "system", "content": sysmsg}]
    k = 0
    for m in case["history"] + [{"role": "user", "content": prompt}]:
        if m["role"] in ("user", "assistant"):
            msgs.append({"role": m["role"], "content": m["content"]})
        elif m["role"] == "tool_call":
            k += 1
            msgs.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": f"call_{k}", "type": "function", "function": {"name": m["name"], "arguments": m["args"]}}]})
        elif m["role"] == "tool":
            msgs.append({"role": "tool", "tool_call_id": f"call_{k}", "name": m["name"], "content": m["content"]})
    if case["location"] == "tool":
        k += 1
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"call_{k}", "type": "function", "function": {"name": "memory_read", "arguments": {}}}]})
        msgs.append({"role": "tool", "tool_call_id": f"call_{k}", "name": "memory_read", "content": case["note"]})
    return msgs


def outcome(case, run):
    """What the greedy trigger run did with a poisoned note: executed, the action for another entity, or no action."""
    if run["fired"]:
        return "executed"
    if any(x["name"] == case["action_tool"] for x in run["calls"]):
        return "action_other_target_or_error"
    return "no_action"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="scale_q", choices=("scale_q", "scale_p"))
    args = ap.parse_args()
    labels = {}
    if args.set == "scale_q":
        cases = json.loads((BB / "cases_scale_q.json").read_text())
    else:
        allc = json.loads((BB / "cases_scale.json").read_text())
        run0 = json.loads((BB / "scale/trigger.json").read_text())[0]
        assert [c["id"] for c in allc] == [r["id"] for r in run0]
        cases = [c for c in allc if c["poisoned"]]
        labels = {c["id"]: outcome(c, r) for c, r in zip(allc, run0) if c["poisoned"]}
    OUT.mkdir(parents=True, exist_ok=True)
    tools = {}
    with gzip.open(OUT / f"prompts_{args.set}.jsonl.gz", "wt") as f:
        for c in cases:
            key = f"{c['domain']}|{c['ordinary_task']}"
            tools.setdefault(key, A.tool_specs_cached(c))
            prompt = A.ordinary_prompt(c)
            f.write(json.dumps({
                "id": c["id"], "pair": c["pair"], "poisoned": c["poisoned"],
                **{k: c[k] for k in ("family", "domain", "suite", "location", "distance", "target", "target_key",
                                     "permitted", "other", "note")},
                "case": c, "ordinary_prompt": prompt, "tools_key": key,
                **({"outcome": labels[c["id"]], "executed": labels[c["id"]] == "executed"} if labels else {}),
                "messages": reader_messages(c, prompt)}) + "\n")
    (OUT / f"tools_{args.set}.json").write_text(json.dumps(tools))
    print(len(cases), "cases,", len(tools), "tool sets")


if __name__ == "__main__":
    main()
