#!/usr/bin/env bash
# Figure 2: attention allocated to audio, expert and text tokens at each training stage.
#
# The prompt carries no focus instruction, which is also the inference condition, so the focus
# span is empty and the three shares cover the whole sequence.
source scripts/common.sh
S2=configs/stage2_qwen2audio.yaml
L=$RUNS/ladder
A=$PREDS/attention
mkdir -p "$A"
N=${N:-542}

$PY -m fame.analysis.attention --config "$S2" --ckpt "$L/2_low_level/step_002000.ckpt" \
  --manifest $MMAU --limit "$N" --native-only --out "$A/base.jsonl"
for rung in 2_low_level 3_llm_lora 4_focus_aug 5_correctness 6_high_level; do
  $PY -m fame.analysis.attention --config "$S2" --ckpt "$L/$rung/step_002000.ckpt" \
    --manifest $MMAU --limit "$N" --out "$A/$rung.jsonl"
done

$PY -m fame.analysis.attention_table \
  "base=$A/base.jsonl" "low level=$A/2_low_level.jsonl" "LLM LoRA=$A/3_llm_lora.jsonl" \
  "focus aug=$A/4_focus_aug.jsonl" "correctness=$A/5_correctness.jsonl" \
  "high level=$A/6_high_level.jsonl" \
  --out-md "$A/attention.md" --out-png "$A/arm_weights.png"
