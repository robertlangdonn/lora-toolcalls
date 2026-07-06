#!/bin/bash
# LoRA fine-tune Llama-3.2-1B on our tool-calling dataset (mlx_lm `tools` format).
# QLoRA: LoRA adapters on a 4-bit frozen base -> tiny memory, fast on M3.
#
# Knobs that matter (the LoRA hyperparameters from step7, now for real):
#   --num-layers   : how many of the model's layers get adapters (more = more capacity)
#   --iters        : training steps
#   --batch-size   : examples per step
#   --learning-rate: the step size (the knob you tuned live in step0/1)
#
# Run:  bash train.sh
set -e
cd "$(dirname "$0")"
PY=~/Work/ondevice-bench/.venv/bin/python

$PY -m mlx_lm lora \
  --model mlx-community/Llama-3.2-1B-Instruct-4bit \
  --train \
  --data data \
  --adapter-path adapters \
  --fine-tune-type lora \
  --num-layers 8 \
  --batch-size 4 \
  --iters 200 \
  --learning-rate 1e-4 \
  --steps-per-report 25 \
  --steps-per-eval 50
