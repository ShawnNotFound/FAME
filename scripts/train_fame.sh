#!/usr/bin/env bash
# Train FAME end to end on one backbone.
#
#   scripts/train_fame.sh qwen2audio
#
# Stage 1 trains the five aspect experts and the projector, each expert on its own aspect corpus.
# Stage 2 trains routing, the projector and the LLM LoRA with expert-level focus augmentation,
# then adds the auxiliary correctness objective and notion-level focus augmentation.
source scripts/common.sh
BACKBONE=${1:?usage: train_fame.sh <backbone>}
S1=configs/stage1_${BACKBONE}.yaml
S2=configs/stage2_${BACKBONE}.yaml
OUT=$RUNS/fame/$BACKBONE

$PY -m fame.training.train_stage1 --config "$S1"

$PY -m fame.training.train_stage2_moe --config "$S2" --out "$OUT/moe" \
  --router-questions $ROUTER_QUESTIONS --lora \
  --steps 2000 --grad-accum 8 --router-lr 3e-4 --proj-lr 1e-5 --lora-lr 5e-6 \
  --focus-aug 1.0 --save-every 500

# The correctness objective needs the model's own answers on the training data.
$PY data_prep/sample_manifest.py --manifest $ROUTER_MANIFEST --n 4000 \
  --out data/router/correctness_pool.jsonl
$PY -m fame.eval.eval_fame --config "$S2" --ckpt "$OUT/moe/step_002000.ckpt" \
  --manifest data/router/correctness_pool.jsonl --max-seconds 30 --dump $CORRECTNESS_LABELS

$PY -m fame.training.train_stage2_correctness --config "$S2" \
  --init-ckpt "$OUT/moe/step_002000.ckpt" --out "$OUT/high" \
  --labels $CORRECTNESS_LABELS --manifest $ROUTER_MANIFEST \
  --focus-file $FOCUS --focus-aug 1.0 \
  --steps 2000 --grad-accum 8 --router-lr 3e-4 --proj-lr 1e-5 --lora-lr 5e-6 --save-every 500

eval_all "$S2" "$OUT/high/step_002000.ckpt" "$PREDS/fame/${BACKBONE}"
