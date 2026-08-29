#!/usr/bin/env bash
# Table 5: does each expert acquire the aspect it was trained for?
#
# Four out-of-domain corpora, each chosen so its label set is exactly one aspect. The routing
# weights are forced one-hot onto each expert in turn, which overrides the router entirely, so
# the router's own preference cannot leak into the comparison. One-hot is on the manifold the
# projector was trained on: Stage 1 routes by oracle. The unmodified router and the frozen
# backbone bracket the forced arms on both sides.
source scripts/common.sh
S2=configs/stage2_qwen2audio.yaml
CKPT=${CKPT:-$RUNS/fame/qwen2audio/high/step_002000.ckpt}
MCQ=data/ood_probe/manifests_mcq
D=$PREDS/expert_expertise
mkdir -p "$D"

for corpus in event_urbansound8k entity_irmas structure_libricount modifier_cremad; do
  for arm in event entity structure modifier relation router native; do
    case $arm in
      router) FLAGS=() ;;
      native) FLAGS=(--native-only) ;;
      *)      FLAGS=(--force-expert "$arm") ;;
    esac
    $PY -m fame.eval.eval_fame --config "$S2" --ckpt "$CKPT" \
      --manifest "$MCQ/${corpus}_mcq.jsonl" --benchmark "$corpus" --max-seconds 30 \
      --dump "$D/${corpus}__${arm}.jsonl" "${FLAGS[@]}"
  done
done
