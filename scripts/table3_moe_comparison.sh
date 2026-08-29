#!/usr/bin/env bash
# Table 3: FAME against representative mixture-of-experts and modality-adaptation methods.
#
# Every arm is the FAME pipeline with exactly one slot replaced by the rule the compared paper
# specifies -- same backbone, same experts, same data, same two stages, same LoRA. That makes
# each row an ablation of one mechanism rather than a comparison of whole systems.
source scripts/common.sh
S2=configs/stage2_qwen2audio.yaml
L=$RUNS/moe_comparison
D=$PREDS/moe_comparison
mkdir -p "$D"

# name              signal    mix           extra
ARMS=(
  "fame             text      conc          "
  "pam              text      top1_shared   "
  "moe_adapter      text      token_topk    "
  "u_sam            text      plain         "
  "gshard           text      conc          --lambda-lb 0.01"
  "mowe_constant    constant  conc          "
  "mowe_audio       audio     conc          "
  "most             text      most          --lambda-lb 0.001"
  "unimoe           text      topp          --lambda-lb 0.01 --lb-anneal"
)

for arm in "${ARMS[@]}"; do
  read -r name signal mix extra <<< "$arm"
  $PY -m fame.training.train_stage2_moe --config "$S2" --out "$L/${name}/moe" \
    --router-questions $ROUTER_QUESTIONS --lora \
    --route-signal "$signal" --route-mix "$mix" $extra \
    --steps 2000 --grad-accum 8 --router-lr 3e-4 --proj-lr 1e-5 --lora-lr 5e-6 \
    --focus-aug 1.0 --save-every 500

  $PY -m fame.training.train_stage2_correctness --config "$S2" \
    --init-ckpt "$L/${name}/moe/step_002000.ckpt" --out "$L/${name}/high" \
    --labels $CORRECTNESS_LABELS --manifest $ROUTER_MANIFEST \
    --focus-file $FOCUS --focus-aug 1.0 \
    --steps 2000 --grad-accum 8 --router-lr 3e-4 --proj-lr 1e-5 --lora-lr 5e-6 --save-every 500

  eval_all "$S2" "$L/${name}/high/step_002000.ckpt" "$D/${name}"
done

$PY -m fame.analysis.results_table --preds "$D" \
  --rows pam,moe_adapter,u_sam,gshard,mowe_constant,mowe_audio,most,unimoe,fame \
  --out "$D/table3_moe_comparison.md"
