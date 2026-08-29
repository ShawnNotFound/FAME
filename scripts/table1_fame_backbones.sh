#!/usr/bin/env bash
# Table 1, the FAME rows: seven backbones, native and after FAME training.
source scripts/common.sh
mkdir -p "$PREDS/native" "$PREDS/fame"

declare -A HOST=(
  [qwen2audio]="qwen:Qwen/Qwen2-Audio-7B-Instruct"
  [omni]="omni:Qwen/Qwen2.5-Omni-3B"
  [af3]="af3:nvidia/audio-flamingo-3-hf"
  [voxtral]="voxtral:mistralai/Voxtral-Mini-3B-2507"
  [ultravox]="ultravox:fixie-ai/ultravox-v0_5-llama-3_1-8b"
  [gemma3n]="gemma3n:google/gemma-3n-E2B-it"
  [glm4voice]="glm4voice:THUDM/glm-4-voice-9b"
)

for backbone in "${!HOST[@]}"; do
  spec=${HOST[$backbone]}
  eval_all_native "${spec%%:*}" "${spec##*:}" "$PREDS/native/$backbone"
  scripts/train_fame.sh "$backbone"
done

for backbone in "${!HOST[@]}"; do
  $PY -m fame.analysis.results_table --preds "$PREDS" \
    --rows "native/$backbone,fame/$backbone" --baseline "native/$backbone" \
    --out "$PREDS/table1_${backbone}.md"
done
