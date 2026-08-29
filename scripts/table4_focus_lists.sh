#!/usr/bin/env bash
# Table 4: notion-level focus vocabularies compared on MMAU-Pro.
#
# Only --focus-file changes: every arm starts from the same mid-level checkpoint and runs the
# identical high-level recipe, and evaluation appends no focus instruction at all.
source scripts/common.sh
S2=configs/stage2_qwen2audio.yaml
INIT=${INIT:-$RUNS/ladder/4_focus_aug/step_002000.ckpt}
L=$RUNS/focus_lists
D=$PREDS/focus_lists
mkdir -p "$D"

for name in mmar13 broader18 compact6 acoustic12; do
  $PY -m fame.training.train_stage2_correctness --config "$S2" --init-ckpt "$INIT" \
    --out "$L/$name" --labels $CORRECTNESS_LABELS --manifest $ROUTER_MANIFEST \
    --focus-file "configs/focus/${name}.json" --focus-aug 1.0 \
    --steps 2000 --grad-accum 8 --router-lr 3e-4 --proj-lr 1e-5 --lora-lr 5e-6 --save-every 500

  $PY -m fame.eval.eval_fame --config "$S2" --ckpt "$L/$name/step_002000.ckpt" \
    --manifest $MMAU --benchmark MMAU --max-seconds 30 --dump "$D/${name}__MMAU.jsonl"
done

$PY -m fame.analysis.results_table --preds "$D" --benchmarks MMAU \
  --rows mmar13,broader18,compact6,acoustic12 --out "$D/table4_focus_lists.md"
