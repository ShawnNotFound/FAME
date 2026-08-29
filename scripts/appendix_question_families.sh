#!/usr/bin/env bash
# Appendix: which MMAU-Pro question families FAME improves, and which stay unsolved.
source scripts/common.sh
$PY -m fame.analysis.question_families \
  --native "$PREDS/native/qwen2audio__MMAU.jsonl" \
  --fame   "$PREDS/fame/qwen2audio__MMAU.jsonl" \
  --manifest $MMAU --out "$PREDS/question_families.md"
