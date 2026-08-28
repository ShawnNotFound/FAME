"""Where the LLM attends: audio, expert and text token shares, layer by layer.

For each question the sequence is `[native audio+text prefix, 32 expert tokens]`. Attention is
read from the answer position (the last position, which is the query the answer is decoded from),
averaged over heads, at every layer. The three spans are disjoint and their shares sum to 1:

  audio   the host model's own audio token positions
  expert  the 32 projected MoE tokens
  text    everything else in the prompt -- instruction, question, options, specials

No focus instruction is appended, which is also the inference condition.

Run once per training stage and compare the rows; the figure in the paper is that comparison.

    python -m fame.analysis.attention --config CFG --ckpt step_002000.ckpt \\
        --manifest .../mmau/manifest.jsonl --limit 542 --out attn_stage6.jsonl

`--native-only` drops the expert block, which is the base model's row. Its expert share is 0 by
construction and its audio and text shares are over a shorter sequence, so read it as a
reference point rather than as a row in the same units.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from fame.data.audio import AudioPreprocessConfig, load_audio_tensor
from fame.data.manifest import EXPERTS
from fame.eval.forced_choice import (
    OPTION_LETTERS,
    build_answer_token_table,
    prompt_for_row,
    score_letter_logits,
)
from fame.models.router import QuestionRouter, RouterInputConfig, build_router_texts
from fame.training.common import freeze_module, load_stage1_modules
from fame.training.config import load_config


def force_eager(model) -> None:
    """Make every attention module return real attention probabilities."""
    if hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation("eager")
        except Exception as exc:
            print(f"[attention] set_attn_implementation failed ({exc}); falling back to config flags")
    configs = [model.config] + [getattr(model.config, key) for key in ("text_config", "audio_config")
                               if hasattr(model.config, key)]
    for config in configs:
        try:
            config._attn_implementation = "eager"
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--subset", default=None, help="optional file of question ids, one per line")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--router-device", default=None)
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda")
    config = load_config(args.config)
    stage1_config, _, backbone, moe_encoder, projection = load_stage1_modules(config, device)
    force_eager(backbone.model)

    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=False)
    if "llm_lora" in checkpoint:
        backbone.apply_lora({"enabled": True, "r": 16, "alpha": 32, "dropout": 0.05,
                             "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]})
        backbone.load_lora_state_dict(checkpoint["llm_lora"])
    projection.load_state_dict(checkpoint["projection"])

    router_device = torch.device(args.router_device) if args.router_device else device
    router = QuestionRouter(checkpoint.get("router_model"),
                            signal=str(checkpoint.get("route_signal", "text")),
                            mix=str(checkpoint.get("route_mix", "conc")),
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
    if args.subset:
        wanted = {line.strip() for line in open(args.subset) if line.strip()}
        rows = [row for row in rows if str(row.get("id")) in wanted]
    if args.limit:
        rows = rows[: args.limit]

    token_table = build_answer_token_table(
        backbone.tokenizer, OPTION_LETTERS[: max(len(r.get("options") or []) for r in rows)])
    embed = backbone.input_embeddings
    dtype = embed.weight.dtype
    cache: dict[str, torch.Tensor] = {}

    started = time.time()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as handle, torch.no_grad():
        for index, row in enumerate(rows, 1):
            wave = load_audio_tensor(str(row["audio_path"]), audio_cfg, cache)
            native = backbone.native_embeds(wave.squeeze(0).cpu().numpy(), prompt_for_row(row)).to(dtype)
            texts = build_router_texts(
                {"questions": [row.get("question", "")], "options": [row.get("options")]}, input_cfg)
            logits, probs, conc = router(texts, router_device,
                                         audio_summary=getattr(backbone, "last_audio_summary", None))
            if args.native_only:
                expert_tokens = native[:0]
            else:
                features = moe_encoder(wave.unsqueeze(0).to(router_device),
                                       routing_probs=probs.index_select(1, perm).to(wave.dtype))["features"]
                expert_tokens = projection(features)[0].to(device).to(dtype)
            sequence = torch.cat([native, expert_tokens], 0)[None]
            n_native = native.shape[0]
            attention_mask = torch.ones(sequence.shape[:2], device=device, dtype=torch.long)

            outputs = backbone.model(inputs_embeds=sequence, attention_mask=attention_mask,
                                     use_cache=False, output_attentions=True)
            if outputs.attentions is None or outputs.attentions[0] is None:
                raise SystemExit("attentions are None: the eager implementation was not applied")
            log_probs = torch.log_softmax(outputs.logits[0, -1].float(), -1)
            scored = score_letter_logits(
                model_wrapper=backbone, log_probs=log_probs, prefix_embeds=sequence[0],
                token_table=token_table,
                allowed_letters=OPTION_LETTERS[: len(row.get("options") or [])])
            gold = str(row.get("answer_letter", "")).strip().upper()

            # audio positions are the ones the processor filled with audio features; the expert
            # block is everything past the native prefix; text is the remainder
            audio_mask = torch.zeros(sequence.shape[1], dtype=torch.bool, device=device)
            audio_mask[backbone.last_audio_positions] = True
            expert_mask = torch.zeros_like(audio_mask)
            expert_mask[n_native:] = True
            text_mask = ~(audio_mask | expert_mask)

            per_layer = []
            for attention in outputs.attentions:
                weights = attention[0, :, -1, :].float().mean(0)      # head-averaged, sums to 1
                per_layer.append([round(float(weights[audio_mask].sum()), 6),
                                  round(float(weights[text_mask].sum()), 6),
                                  round(float(weights[expert_mask].sum()), 6)])
            handle.write(json.dumps({
                "qid": row.get("id"), "category": row.get("category", "ALL"),
                "pred": scored["pred_letter"], "gold": gold,
                "correct": scored["pred_letter"] == gold,
                "n_native": n_native, "n_expert": int(expert_tokens.shape[0]),
                "routing": [round(x, 5) for x in probs[0].float().cpu().tolist()],
                "conc": round(float(conc.mean()), 3),
                "attn": per_layer,                                    # [layer][audio, text, expert]
            }) + "\n")
            del outputs
            if index % 25 == 0:
                handle.flush()
                elapsed = time.time() - started
                print(f"[attention] {index}/{len(rows)} {elapsed / 60:.1f} min, "
                      f"eta {elapsed / index * (len(rows) - index) / 60:.1f} min", flush=True)
    print(f"[attention] wrote {len(rows)} records -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
