"""Score a FAME checkpoint on one benchmark.

    python -m fame.eval.eval_fame --config CFG --ckpt step_002000.ckpt \\
        --manifest .../manifest.jsonl --benchmark MMAU --dump preds.jsonl

`--native-only` drops the expert block and scores the frozen host model, which is the base row
of every comparison. `--force-expert` replaces the router's output with a one-hot vector, which
is how each expert is evaluated on its matched OOD corpus.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from fame.data.audio import AudioPreprocessConfig, load_audio_tensor
from fame.data.manifest import EXPERTS
from fame.eval.forced_choice import (
    OPTION_LETTERS,
    build_answer_token_table,
    forward_language_model,
    prompt_for_row,
    score_letter_logits,
)
from fame.eval.metrics import format_scores, score_rows
from fame.models.router import QuestionRouter, RouterInputConfig, build_router_texts, describe
from fame.training.common import freeze_module, load_stage1_modules
from fame.training.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--benchmark", default="MMAU", help="selects the reported metric")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--router-device", default=None)
    parser.add_argument("--dump", default=None, help="write per-item {qid,pred,gold,correct,route}")
    parser.add_argument("--native-only", action="store_true",
                        help="score the frozen host model with no expert tokens")
    parser.add_argument("--force-expert", default=None, choices=EXPERTS,
                        help="override the router with a one-hot vector on this expert")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    config = load_config(args.config)
    stage1_config, _, backbone, moe_encoder, projection = load_stage1_modules(config, device)

    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=False)
    if "llm_lora" in checkpoint and not args.native_only:
        backbone.apply_lora({"enabled": True, "r": 16, "alpha": 32, "dropout": 0.05,
                             "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]})
        backbone.load_lora_state_dict(checkpoint["llm_lora"])
    projection.load_state_dict(checkpoint["projection"])

    router_device = torch.device(args.router_device) if args.router_device else device
    # the routing rule comes from the checkpoint, so a checkpoint can never be scored under a
    # different rule than it was trained with
    signal = str(checkpoint.get("route_signal", "text"))
    mix = str(checkpoint.get("route_mix", "conc"))
    print(f"[eval] ROUTE {describe(signal, mix)} (from checkpoint)", flush=True)
    router = QuestionRouter(checkpoint.get("router_model"), signal=signal, mix=mix,
                            audio_dim=int(backbone.input_embeddings.weight.shape[1])).to(router_device)
    router.head.load_state_dict(checkpoint["router_head"])
    router.conc.load_state_dict(checkpoint["router_conc"])
    if args.router_device:
        moe_encoder.to(router_device)
        projection.to(router_device)
    for module in (backbone, moe_encoder, projection, router):
        module.eval()
    freeze_module(backbone, True)
    freeze_module(moe_encoder, True)

    perm = torch.tensor([EXPERTS.index(name) for name in moe_encoder.expert_names], device=router_device)
    input_cfg = RouterInputConfig.from_dict(config.get("router_input"))
    audio_cfg = AudioPreprocessConfig.from_dict(
        {**(stage1_config.get("audio") or {}), "max_duration_seconds": args.max_seconds})

    rows = [json.loads(line) for line in open(args.manifest)]
    if args.limit:
        rows = rows[: args.limit]
    token_table = build_answer_token_table(
        backbone.tokenizer, OPTION_LETTERS[: max(len(r.get("options") or []) for r in rows)])

    embed = backbone.input_embeddings
    dtype = embed.weight.dtype
    cache: dict[str, torch.Tensor] = {}
    results: list[dict] = []
    with torch.no_grad():
        for row in rows:
            wave = load_audio_tensor(str(row["audio_path"]), audio_cfg, cache)
            native = backbone.native_embeds(wave.squeeze(0).cpu().numpy(), prompt_for_row(row)).to(dtype)
            texts = build_router_texts(
                {"questions": [str(row.get("question", ""))], "options": [row.get("options")]}, input_cfg)
            logits, probs, _ = router(texts, router_device,
                                      audio_summary=getattr(backbone, "last_audio_summary", None))

            if args.native_only:
                sequence = native[None]
            else:
                routing = probs.index_select(1, perm).to(wave.dtype)
                if args.force_expert is not None:
                    # total override: every other expert gets exactly zero, so the router's own
                    # preference cannot leak into the comparison
                    routing = torch.zeros_like(routing)
                    routing[:, moe_encoder.expert_names.index(args.force_expert)] = 1.0
                token_gate = (lambda stacked: router.token_weights(stacked, logits.index_select(1, perm))) \
                    if mix == "token_topk" else None
                features = moe_encoder(wave.unsqueeze(0).to(router_device),
                                       routing_probs=routing, token_gate=token_gate)["features"]
                sequence = torch.cat([native, projection(features)[0].to(device).to(dtype)], 0)[None]

            attention_mask = torch.ones(sequence.shape[:2], device=device, dtype=torch.long)
            outputs = forward_language_model(backbone, sequence, attention_mask)
            log_probs = torch.log_softmax(outputs.logits[0, -1].float(), -1)
            scored = score_letter_logits(
                model_wrapper=backbone, log_probs=log_probs, prefix_embeds=sequence[0],
                token_table=token_table,
                allowed_letters=OPTION_LETTERS[: len(row.get("options") or [])])
            gold = str(row.get("answer_letter", "")).strip().upper()
            results.append({
                "qid": row.get("id"),
                "pred": scored["pred_letter"],
                "gold": gold,
                "correct": scored["pred_letter"] == gold,
                "category": row.get("category", "ALL"),
                "route": [round(float(x), 4) for x in probs[0].float().cpu().tolist()],
            })

    if args.dump:
        Path(args.dump).parent.mkdir(parents=True, exist_ok=True)
        with open(args.dump, "w") as handle:
            for result in results:
                handle.write(json.dumps(result) + "\n")
        print(f"[eval] wrote {len(results)} predictions to {args.dump}", flush=True)

    print(format_scores(args.benchmark, score_rows(results)), flush=True)
    categories = sorted({r["category"] for r in results})
    if len(categories) > 1:
        for category in categories:
            subset = [r for r in results if r["category"] == category]
            print(f"  {category}: {100 * sum(r['correct'] for r in subset) / len(subset):.2f} "
                  f"(n={len(subset)})", flush=True)


if __name__ == "__main__":
    main()
