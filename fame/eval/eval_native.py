"""Score a model's native performance -- no FAME training, no expert tokens.

Same manifests, same 30 s centre crop and the same hard-matching forced-choice scorer as
`eval_fame.py`, so a native row and a FAME row are directly comparable.

    python -m fame.eval.eval_native --model qwen --path Qwen/Qwen2-Audio-7B-Instruct \\
        --manifest .../manifest.jsonl --benchmark MMAU --dump preds.jsonl
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import torch

from fame.data.audio import AudioPreprocessConfig, load_audio_tensor
from fame.eval.forced_choice import (
    OPTION_LETTERS,
    build_answer_token_table,
    forward_language_model,
    prompt_for_row,
    score_letter_logits,
)
from fame.eval.metrics import format_scores, score_rows
from fame.training.common import BACKBONE_WRAPPERS

# models that are only ever scored natively, never trained
NATIVE_ONLY = {
    "qwenaudiochat": ("fame.models.backbones.qwenaudiochat", "QwenAudioChatWrapper"),
    "granitespeech": ("fame.models.backbones.granitespeech", "GraniteSpeechWrapper"),
    "meralion": ("fame.models.backbones.meralion", "MERaLiONWrapper"),
    "salmonn": ("fame.models.backbones.salmonn", "SALMONNWrapper"),
    "kimi": ("fame.models.backbones.kimi_audio", "KimiAudioWrapper"),
    "baichuan": ("fame.models.backbones.baichuan_omni", "BaichuanOmniWrapper"),
}
REGISTRY = {**BACKBONE_WRAPPERS, **NATIVE_ONLY}


def build(model: str, path: str, device, **kwargs):
    if model not in REGISTRY:
        raise SystemExit(f"unknown model {model!r}; expected one of {sorted(REGISTRY)}")
    module_name, class_name = REGISTRY[model]
    wrapper_cls = getattr(importlib.import_module(module_name), class_name)
    return wrapper_cls(model_name_or_path=path, **kwargs).to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=sorted(REGISTRY))
    parser.add_argument("--path", required=True, help="HF repo id or local checkpoint directory")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--benchmark", default="MMAU")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--salmonn-paths", default=None,
                        help="SALMONN only: JSON with the llama/whisper/beats/ckpt paths")
    parser.add_argument("--dump", default=None)
    args = parser.parse_args()

    device = torch.device("cuda")
    kwargs = {}
    if args.salmonn_paths:
        kwargs["paths"] = json.load(open(args.salmonn_paths))
    model = build(args.model, args.path, device, **kwargs)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    dtype = model.input_embeddings.weight.dtype
    audio_cfg = AudioPreprocessConfig.from_dict(
        {"sample_rate": 16000, "max_duration_seconds": args.max_seconds, "crop_mode_eval": "center"})

    rows = [json.loads(line) for line in open(args.manifest)]
    if args.limit:
        rows = rows[: args.limit]
    token_table = build_answer_token_table(
        model.tokenizer, OPTION_LETTERS[: max(len(r.get("options") or []) for r in rows)])

    cache: dict[str, torch.Tensor] = {}
    results: list[dict] = []
    with torch.no_grad():
        for row in rows:
            wave = load_audio_tensor(str(row["audio_path"]), audio_cfg, cache)
            sequence = model.native_embeds(wave.squeeze(0).cpu().numpy(), prompt_for_row(row)).to(dtype)[None]
            attention_mask = torch.ones(sequence.shape[:2], device=device, dtype=torch.long)
            outputs = forward_language_model(model, sequence, attention_mask)
            log_probs = torch.log_softmax(outputs.logits[0, -1].float(), -1)
            scored = score_letter_logits(
                model_wrapper=model, log_probs=log_probs, prefix_embeds=sequence[0],
                token_table=token_table,
                allowed_letters=OPTION_LETTERS[: len(row.get("options") or [])])
            gold = str(row.get("answer_letter", "")).strip().upper()
            results.append({"qid": row.get("id"), "pred": scored["pred_letter"], "gold": gold,
                            "correct": scored["pred_letter"] == gold,
                            "category": row.get("category", "ALL")})

    if args.dump:
        Path(args.dump).parent.mkdir(parents=True, exist_ok=True)
        with open(args.dump, "w") as handle:
            for result in results:
                handle.write(json.dumps(result) + "\n")
        print(f"[native] wrote {len(results)} predictions to {args.dump}", flush=True)
    print(format_scores(args.benchmark, score_rows(results)), flush=True)


if __name__ == "__main__":
    main()
