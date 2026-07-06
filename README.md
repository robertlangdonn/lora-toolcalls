# lora-toolcalls

Fine-tune a small model to call tools reliably, on a MacBook, with LoRA — and **measure what
the adapter costs at inference**. A compact, honest, end-to-end example on Apple Silicon (MLX).

A **2.8M-parameter adapter (0.23% of a 1B model)** clearly improved held-out tool-calling on a small
test set, trained in ~18 minutes on an M3 Air. Kept separate, that adapter costs **~15–20% decode
speed**; fused, it costs a 680 MB weight copy instead. The scripts below reproduce all of it.

> Scope: this is a **toy/learning artifact**, not a benchmark. The test set is 15 examples, the tools
> and templates are fixed, and the eval is a simple string matcher. Read the numbers as "the fine-tune
> clearly helped on this toy," not as a general accuracy claim.

## The result (15-example held-out test)

| Metric | Base (`Llama-3.2-1B-Instruct-4bit`) | + LoRA |
|---|---|---|
| Tool calls correct | 6/10 | **9/10** |
| Correctly declined (no-tool, unseen chit-chat) | 0/5 | **4/5** |
| **Overall** | **6/15 (40%)** | **13/15 (87%)** |

Inference cost (M3, `stream_generate` tok/s, few runs on a fanless laptop — treat as ~±, not exact):

| Config | Speed | Peak RAM | On disk |
|---|---|---|---|
| Base only | ~102 tok/s | 0.80 GB | — |
| Base + adapter (separate) | ~84 tok/s | 0.82 GB | +11 MB |
| Fused | ~101 tok/s | 0.80 GB | 680 MB |

## Reproduce

```bash
# 0. deps: an env with mlx + mlx-lm (Apple Silicon)
pip install mlx mlx-lm

# 1. build the dataset (mlx-lm `tools` format; test entities disjoint from train)
python generate_data.py

# 2. baseline: how well does the BASE model do? (the "before" number)
python eval.py

# 3. LoRA fine-tune (rank 8, 8 layers, lr 1e-4, 200 iters) -> ./adapters
bash train.sh

# 4. after: re-run eval with the adapter
python eval.py --adapter-path adapters

# 5. inference cost: base vs adapter-separate vs fused
python -m mlx_lm fuse --model mlx-community/Llama-3.2-1B-Instruct-4bit \
  --adapter-path adapters --save-path fused
python measure_cost.py
```

## What's here

| File | Does |
|---|---|
| `generate_data.py` | Builds `data/{train,valid,test}.jsonl`. 3 tools + no-tool chit-chat; test entities AND chit-chat held out from train (disjoint pools) so the score isn't memorization. Holds out values, not the task distribution — so it shows slot-filling generalization, not broad tool-use skill. |
| `train.sh` | The `mlx_lm lora` command with the hyperparameters. |
| `eval.py` | Scores tool-call correctness + no-tool discipline on the test set. Same code for base and adapter. |
| `measure_cost.py` | Decode speed + peak RAM for base / adapter-separate / fused. Uses `stream_generate`'s per-token accounting (a fixed-token-count harness inflates tok/s when the model stops early). |

## Notes worth knowing

- **The adapter isn't free at inference.** Separate = ~16% slower (extra `B·A` matmuls per token);
  fused = base speed but a full weight copy. Trade speed/footprint vs. a swappable 11 MB adapter.
- **Learning rate matters.** At 2e-4 the loss diverged (val 1.83 → 2.41); 1e-4 converged (→ 0.012).
- **Read the failures.** After fine-tuning, "who wrote Hamlet?" → `get_weather{city: "Hamlet"}` —
  the model overfit "capitalized proper noun ⇒ city." A clean 86% still hides a real artifact.

## License

MIT
