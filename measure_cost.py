"""
Measure the INFERENCE cost of the LoRA adapter — the part most fine-tuning write-ups skip.

A LoRA adapter can be used two ways at inference:
  (A) SEPARATE  — keep base + adapter apart; every layer computes  W(x) + scale*(B@A)(x).
                  Zero extra disk, but two extra small matmuls per adapted layer each token.
  (B) FUSED     — merge W' = W + scale*(B@A) once, ahead of time (mlx_lm.fuse). No runtime
                  add-on math (same shape as base), but you ship a full copy of the weights.

We measure peak RAM and decode tok/s for: base, base+adapter (separate), fused — same prompt,
warmed, median of a few runs. The question: what does the adapter actually cost you at runtime?

Run:  ~/Work/ondevice-bench/.venv/bin/python measure_cost.py
"""

import statistics
import mlx.core as mx
from mlx_lm import load, stream_generate

# A prompt that makes EVERY config decode a long, comparable output (so we measure pure decode
# speed, not who-stops-first). We ask for prose, not a tool call, and force the full length.
PROMPT = "Write a few sentences about the city of Helsinki."
N_TOK, RUNS = 120, 3

def bench(name, model_path, adapter_path=None):
    model, tok = load(model_path, adapter_path=adapter_path)
    prompt = tok.apply_chat_template([{"role": "user", "content": PROMPT}], add_generation_prompt=True)
    # warmup
    for _ in stream_generate(model, tok, prompt, max_tokens=N_TOK):
        pass
    speeds, toks = [], 0
    mx.reset_peak_memory()
    for _ in range(RUNS):
        last = None
        for resp in stream_generate(model, tok, prompt, max_tokens=N_TOK):
            last = resp
        speeds.append(last.generation_tps)      # library-measured tok/s over ACTUAL tokens
        toks = last.generation_tokens
    peak = mx.get_peak_memory() / 1e9
    print(f"{name:22} | {statistics.median(speeds):6.1f} tok/s | peak {peak:5.2f} GB | ({toks} tok)")
    return statistics.median(speeds), peak

print(f"prompt={PROMPT!r}  tokens={N_TOK}  median of {RUNS}\n")
print(f"{'config':22} | {'speed':>12} | {'peak RAM':>9}")
print("-" * 52)
bench("base only",        "mlx-community/Llama-3.2-1B-Instruct-4bit")
bench("base + adapter",   "mlx-community/Llama-3.2-1B-Instruct-4bit", adapter_path="adapters")
# fused: run  `~/Work/ondevice-bench/.venv/bin/python -m mlx_lm fuse \
#              --model mlx-community/Llama-3.2-1B-Instruct-4bit --adapter-path adapters --save-path fused`
import os
if os.path.isdir(os.path.join(os.path.dirname(__file__), "fused")):
    bench("fused",         os.path.join(os.path.dirname(__file__), "fused"))
else:
    print("\n(fused not built yet — run mlx_lm fuse to add the fused row; see comment above.)")
