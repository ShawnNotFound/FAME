#!/usr/bin/env bash
# Table 2: the step-by-step ladder on Qwen2-Audio. Each rung adds one ingredient to the one
# above it, so every row differs from its predecessor in exactly one flag.
source scripts/common.sh
S2=configs/stage2_qwen2audio.yaml
L=$RUNS/ladder
D=$PREDS/ladder
mkdir -p "$D"

MOE="$PY -m fame.training.train_stage2_moe --config $S2 --router-questions $ROUTER_QUESTIONS \
  --steps 2000 --grad-accum 8 --router-lr 3e-4 --proj-lr 1e-5 --lora-lr 5e-6 --save-every 500"

# 1  base model
eval_all_native qwen Qwen/Qwen2-Audio-7B-Instruct "$D/1_base"

# 2  + low level training: routing and the projector, LLM frozen, no focus augmentation
$MOE --out "$L/2_low_level" --focus-aug 0
eval_all "$S2" "$L/2_low_level/step_002000.ckpt" "$D/2_low_level"

# 3  + LLM LoRA
$MOE --out "$L/3_llm_lora" --focus-aug 0 --lora
eval_all "$S2" "$L/3_llm_lora/step_002000.ckpt" "$D/3_llm_lora"

# 4  + expert-level focus augmentation
$MOE --out "$L/4_focus_aug" --focus-aug 1.0 --lora
eval_all "$S2" "$L/4_focus_aug/step_002000.ckpt" "$D/4_focus_aug"

# the correctness objective needs the rung-4 model's own answers on the training data
$PY data_prep/sample_manifest.py --manifest $ROUTER_MANIFEST --n 4000 \
  --out data/router/correctness_pool.jsonl
$PY -m fame.eval.eval_fame --config "$S2" --ckpt "$L/4_focus_aug/step_002000.ckpt" \
  --manifest data/router/correctness_pool.jsonl --max-seconds 30 --dump $CORRECTNESS_LABELS

CORRECT="$PY -m fame.training.train_stage2_correctness --config $S2 \
  --init-ckpt $L/4_focus_aug/step_002000.ckpt --labels $CORRECTNESS_LABELS \
  --manifest $ROUTER_MANIFEST --steps 2000 --grad-accum 8 --router-lr 3e-4 --proj-lr 1e-5 --lora-lr 5e-6 --save-every 500"

# 5  + auxiliary correctness prediction, focus augmentation still expert-level
$CORRECT --out "$L/5_correctness" --focus expert --focus-aug 1.0
eval_all "$S2" "$L/5_correctness/step_002000.ckpt" "$D/5_correctness"

# 6  + high level: notion-level focus augmentation
$CORRECT --out "$L/6_high_level" --focus-file $FOCUS --focus-aug 1.0
eval_all "$S2" "$L/6_high_level/step_002000.ckpt" "$D/6_high_level"

$PY -m fame.analysis.results_table --preds "$D" \
  --rows 1_base,2_low_level,3_llm_lora,4_focus_aug,5_correctness,6_high_level \
  --baseline 1_base --out "$D/table2_ladder.md"
