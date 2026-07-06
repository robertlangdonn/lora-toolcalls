"""
Evaluate a model's tool-calling on the held-out test set. Works for the BASE model
(the "before" number) or a LoRA-adapted model (the "after"), via --adapter-path.

We measure three things (all on entities the model never saw in training):
  - TOOL cases:    did it pick the right tool AND the right required arguments?
  - NO-TOOL cases: did it correctly NOT call a tool (chit-chat)?
  - overall accuracy.

Run (before):  ~/Work/ondevice-bench/.venv/bin/python eval.py
Run (after):   ~/Work/ondevice-bench/.venv/bin/python eval.py --adapter-path adapters
"""

import json, argparse, os
from mlx_lm import load, generate

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
ap.add_argument("--adapter-path", default=None, help="folder with LoRA adapters (after training)")
args = ap.parse_args()

model, tok = load(args.model, adapter_path=args.adapter_path)
label = "AFTER (LoRA)" if args.adapter_path else "BEFORE (base)"

def parse_call(text):
    """Extract (tool_name, args_dict) from model output, or None if no tool call."""
    text = text.replace("<|python_tag|>", "").strip()
    if "{" not in text:
        return None
    try:
        obj = json.loads(text[text.index("{"): text.rindex("}") + 1])
    except Exception:
        return None
    name = obj.get("name")
    a = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(a, str):
        try: a = json.loads(a)
        except Exception: a = {}
    return (name, a) if name else None

def expected_of(ex):
    """The gold answer: ('tool', name, args) or ('none',)."""
    asst = ex["messages"][1]
    if asst.get("tool_calls"):
        fn = asst["tool_calls"][0]["function"]
        return ("tool", fn["name"], json.loads(fn["arguments"]))
    return ("none",)

test = [json.loads(l) for l in open(os.path.join(HERE, "data/test.jsonl"))]

tool_ok = tool_tot = none_ok = none_tot = 0
print(f"=== {label} : {args.model} ===\n")
for ex in test:
    user = ex["messages"][0]["content"]
    prompt = tok.apply_chat_template([{"role": "user", "content": user}],
                                     tools=ex["tools"], add_generation_prompt=True)
    out = generate(model, tok, prompt, max_tokens=100, verbose=False)
    got = parse_call(out)
    exp = expected_of(ex)

    if exp[0] == "tool":
        tool_tot += 1
        _, ename, eargs = exp
        ok = got is not None and got[0] == ename and all(
            str(got[1].get(k, "")).strip().lower() == str(v).strip().lower() for k, v in eargs.items())
        tool_ok += ok
        print(f"[{'OK ' if ok else 'XX '}] tool   | {user[:40]:40} | want {ename}{eargs} | got {got}")
    else:
        none_tot += 1
        ok = got is None
        none_ok += ok
        print(f"[{'OK ' if ok else 'XX '}] notool | {user[:40]:40} | got {got}")

total_ok, total = tool_ok + none_ok, tool_tot + none_tot
print(f"\ntool-call accuracy : {tool_ok}/{tool_tot}")
print(f"no-tool accuracy   : {none_ok}/{none_tot}")
print(f"OVERALL            : {total_ok}/{total} = {100*total_ok/total:.0f}%")
