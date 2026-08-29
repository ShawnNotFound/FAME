# Shared paths and defaults. Source this from every runner.
set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

PY=${PY:-python}

BENCH=data/benchmarks
MMAU=$BENCH/mmau_pro/manifest.jsonl        # MMAU-Pro,   3,336 items
MUCHO=$BENCH/mucho_music/manifest.jsonl    # MuCho Music, 1,187 items
CLOTHO=$BENCH/clotho_aqa/manifest.jsonl    # Clotho AQA,    620 items
ADQA=$BENCH/adqa/manifest.jsonl            # ADQA,        2,872 items

ROUTER_MANIFEST=data/router/router_train_manifest.jsonl
ROUTER_QUESTIONS=data/router/router_questions.jsonl
CORRECTNESS_LABELS=data/router/correctness_labels.jsonl

FOCUS=configs/focus/mmar13.json
RUNS=${RUNS:-runs}
PREDS=${PREDS:-preds}

# Evaluate one checkpoint on all four benchmarks and dump per-item predictions.
eval_all () {                # eval_all <config> <ckpt> <dump-prefix> [extra flags...]
  local config=$1 ckpt=$2 prefix=$3; shift 3
  for spec in "MMAU:$MMAU" "MuCho:$MUCHO" "Clotho:$CLOTHO" "ADQA:$ADQA"; do
    local name=${spec%%:*} manifest=${spec##*:}
    $PY -m fame.eval.eval_fame --config "$config" --ckpt "$ckpt" --manifest "$manifest" \
      --benchmark "$name" --max-seconds 30 --dump "${prefix}__${name}.jsonl" "$@"
  done
}

# Same, for a model with no FAME checkpoint.
eval_all_native () {         # eval_all_native <model-key> <path> <dump-prefix>
  local model=$1 path=$2 prefix=$3
  for spec in "MMAU:$MMAU" "MuCho:$MUCHO" "Clotho:$CLOTHO" "ADQA:$ADQA"; do
    local name=${spec%%:*} manifest=${spec##*:}
    $PY -m fame.eval.eval_native --model "$model" --path "$path" --manifest "$manifest" \
      --benchmark "$name" --max-seconds 30 --dump "${prefix}__${name}.jsonl"
  done
}
