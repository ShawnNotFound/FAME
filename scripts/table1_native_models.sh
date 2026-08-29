#!/usr/bin/env bash
# Table 1, the reference rows: models scored natively, never trained.
#
# The first block goes through the shared registry. The rest need their own environment or their
# own vendored repository, so each is run separately -- see the table in README.md. Run those
# blocks under the environment each model requires; this file records the invocations, not a
# single runnable session.
source scripts/common.sh
D=$PREDS/native
mkdir -p "$D"

eval_all_native kimi          moonshotai/Kimi-Audio-7B-Instruct           "$D/kimi_audio_7b"
eval_all_native meralion      MERaLiON/MERaLiON-AudioLLM-Whisper-SEA-LION "$D/meralion"
eval_all_native baichuan      baichuan-inc/Baichuan-Omni-1d5              "$D/baichuan_omni_15"
eval_all_native qwenaudiochat Qwen/Qwen-Audio-Chat                        "$D/qwen_audio_chat"
eval_all_native granitespeech ibm-granite/granite-speech-3.3-2b           "$D/granite_speech_2b"

for size in 7b 13b; do
  for spec in "MMAU:$MMAU" "MuCho:$MUCHO" "Clotho:$CLOTHO" "ADQA:$ADQA"; do
    $PY -m fame.eval.eval_native --model salmonn --path salmonn \
      --salmonn-paths "configs/salmonn_${size}.json" \
      --manifest "${spec##*:}" --benchmark "${spec%%:*}" \
      --dump "$D/salmonn_${size}__${spec%%:*}.jsonl"
  done
done

# MiniCPM-o 2.6 -- transformers 4.48
for spec in "MMAU:$MMAU" "MuCho:$MUCHO" "Clotho:$CLOTHO" "ADQA:$ADQA"; do
  $PY -m fame.eval.native_minicpmo --model openbmb/MiniCPM-o-2_6 \
    --manifest "${spec##*:}" --out "$D/minicpm_o_26__${spec%%:*}.jsonl"
done

# LTU, LTU-AS and GAMA -- one transformers fork each, and LTU and LTU-AS are different models
# rather than two checkpoints of one. KEEP_FORK selects which fork is importable, ALIAS_FORK_AS
# resolves the dotted name GAMA's fork imports itself under, and GAMA runs in fp32.
for spec in "MMAU:$MMAU" "MuCho:$MUCHO" "Clotho:$CLOTHO" "ADQA:$ADQA"; do
  KEEP_FORK=$LTU_FORK $PY -m fame.eval.native_ltu --variant ltu \
    --base "$LTU_BASE" --ckpt "$LTU_CKPT" \
    --manifest "${spec##*:}" --out "$D/ltu__${spec%%:*}.jsonl"

  KEEP_FORK=$LTU_AS_FORK WHISPER_V1=$WHISPER_V1 $PY -m fame.eval.native_ltu --variant ltu_as \
    --base "$LTU_AS_BASE" --ckpt "$LTU_AS_CKPT" \
    --manifest "${spec##*:}" --out "$D/ltu_as__${spec%%:*}.jsonl"

  KEEP_FORK=$GAMA_FORK ALIAS_FORK_AS=hf.transformers.src.transformers $PY -m fame.eval.native_ltu \
    --variant gama --base "$GAMA_BASE" --ckpt "$GAMA_CKPT" \
    --manifest "${spec##*:}" --out "$D/gama__${spec%%:*}.jsonl"
done

# MU-LLaMA -- its own LLaMA implementation, run from inside its repository
for spec in "MMAU:$MMAU" "MuCho:$MUCHO" "Clotho:$CLOTHO" "ADQA:$ADQA"; do
  $PY -m fame.eval.native_mullama --repo "$MULLAMA_REPO" --ckpt "$MULLAMA_CKPT" \
    --llama-dir "$MULLAMA_LLAMA" --probe 3 \
    --manifest "${spec##*:}" --out "$D/mu_llama__${spec%%:*}.jsonl"
done

$PY -m fame.analysis.results_table --preds "$D" \
  --rows kimi_audio_7b,minicpm_o_26,meralion,baichuan_omni_15,qwen_audio_chat,gama,salmonn_13b,ltu_as,salmonn_7b,granite_speech_2b,mu_llama,ltu \
  --out "$D/table1_native.md"
