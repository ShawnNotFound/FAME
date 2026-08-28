"""Auxiliary correctness prediction, and high-level focus augmentation.

Two tasks are mixed 50/50 from the same training manifest:

* a **decision** batch, which shows the model an answer it produced on an earlier forced-choice
  pass and asks whether that answer should be reconsidered. The target is Yes when the earlier
  pass was wrong and No when it was right, so the supervision comes from comparing that pass
  against the gold label and needs no extra annotation;
* an **answer retention** batch, ordinary forced-choice answering, which carries the focus
  augmentation and keeps the answering behaviour from drifting.

``--focus expert`` appends the aspect of the row's gold expert, i.e. it continues the mid-level
augmentation. ``--focus-file`` instead draws a random notion-level instruction from that file,
which is the high-level stage: the instruction is unrelated to the question's own label, so the
model has to decide from the audio whether the named focus is supported.

The router, the projector and the LLM are trained jointly on this signal, continuing from
``--init-ckpt``; the audio encoder stays fixed.

    # mid level complete
    python -m fame.training.train_stage2_correctness --init-ckpt A.ckpt --focus expert ...

    # high level
    python -m fame.training.train_stage2_correctness --init-ckpt A.ckpt \\
        --focus-file configs/focus/mmar13.json ...
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

import torch

from fame.data.audio import AudioPreprocessConfig, load_audio_tensor
from fame.data.manifest import EXPERTS
from fame.eval.forced_choice import encode_text, prompt_for_row
from fame.models.router import QuestionRouter, RouterInputConfig, build_router_texts, describe
from fame.training.common import freeze_module, load_stage1_modules
from fame.training.config import load_config, set_seed
from fame.training.train_stage2_moe import EXPERT_FOCUS

RECONSIDER = (" Your answer was ({pred}). Should you reconsider your answer and check audio "
              "again? Answer Yes or No.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--init-ckpt", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--labels", required=True,
                        help="jsonl of {qid, pred, correct} from a forced-choice pass over --manifest")
    parser.add_argument("--manifest", required=True, help="the training manifest")
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--router-lr", type=float, default=3e-4)
    parser.add_argument("--proj-lr", type=float, default=1e-5)
    parser.add_argument("--lora-lr", type=float, default=5e-6)
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--focus", default="expert", choices=["expert", "none"],
                        help="focus augmentation for retention batches when --focus-file is unset")
    parser.add_argument("--focus-file", default=None,
                        help="notion-level focus vocabulary; one entry is drawn at random per example")
    parser.add_argument("--focus-aug", type=float, default=1.0,
                        help="probability of appending a focus instruction to a retention question")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--router-device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    config = load_config(args.config)
    set_seed(int(args.seed) if args.seed is not None else int(config.get("seed", 1234)))

    stage1_config, _, backbone, moe_encoder, projection = load_stage1_modules(config, device)
    checkpoint = torch.load(args.init_ckpt, map_location=device, weights_only=False)

    backbone.apply_lora({"enabled": True, "r": 16, "alpha": 32, "dropout": 0.05,
                         "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]})
    if "llm_lora" not in checkpoint:
        raise SystemExit("--init-ckpt has no LoRA; this stage continues the mid-level LoRA run")
    backbone.load_lora_state_dict(checkpoint["llm_lora"])
    projection.load_state_dict(checkpoint["projection"])

    router_device = torch.device(args.router_device) if args.router_device else device
    # the routing rule is inherited from the checkpoint, never re-declared by a flag
    signal = str(checkpoint.get("route_signal", "text"))
    mix = str(checkpoint.get("route_mix", "conc"))
    print(f"[correctness] ROUTE {describe(signal, mix)} (inherited from --init-ckpt)", flush=True)
    router = QuestionRouter(
        checkpoint.get("router_model"), signal=signal, mix=mix,
        audio_dim=int(backbone.input_embeddings.weight.shape[1]),
    ).to(router_device)
    router.head.load_state_dict(checkpoint["router_head"])
    router.conc.load_state_dict(checkpoint["router_conc"])
    if args.router_device:
        moe_encoder.to(router_device)
        projection.to(router_device)
    freeze_module(moe_encoder, True)
    freeze_module(projection, False)
    moe_encoder.eval()
    projection.train()
    router.train()
    backbone.eval()
    if hasattr(backbone.model, "gradient_checkpointing_enable"):
        backbone.model.gradient_checkpointing_enable()
        backbone.model.config.use_cache = False

    perm = torch.tensor([EXPERTS.index(name) for name in moe_encoder.expert_names], device=router_device)
    input_cfg = RouterInputConfig.from_dict(config.get("router_input"))
    audio_cfg = AudioPreprocessConfig.from_dict(
        {**(stage1_config.get("audio") or {}), "max_duration_seconds": args.max_seconds})

    focus_vocab = None
    if args.focus_file:
        focus_vocab = [v for k, v in json.load(open(args.focus_file)).items() if k != "base"]
        print(f"[correctness] notion-level focus: {len(focus_vocab)} instructions "
              f"@ p={args.focus_aug}", flush=True)
    else:
        print(f"[correctness] {args.focus}-level focus @ p={args.focus_aug}", flush=True)

    embed = backbone.input_embeddings
    dtype = embed.weight.dtype
    eos = int(getattr(backbone.tokenizer, "eos_token_id", 0) or 0)

    def expert_tokens(wave: torch.Tensor, question: str, options) -> torch.Tensor:
        texts = build_router_texts({"questions": [question], "options": [options]}, input_cfg)
        logits, probs, _ = router(texts, router_device,
                                  audio_summary=getattr(backbone, "last_audio_summary", None))
        token_gate = (lambda stacked: router.token_weights(stacked, logits.index_select(1, perm))) \
            if mix == "token_topk" else None
        features = moe_encoder(wave.unsqueeze(0).to(router_device),
                               routing_probs=probs.index_select(1, perm).to(wave.dtype),
                               token_gate=token_gate)["features"]
        return projection(features)[0].to(device).to(dtype)

    def sequence_loss(prefix: torch.Tensor, target_text: str) -> torch.Tensor:
        target = torch.tensor(encode_text(backbone.tokenizer, target_text) + [eos], device=device)
        sequence = torch.cat([prefix, embed(target).to(dtype)], 0)[None]
        labels = torch.cat([torch.full((prefix.shape[0],), -100, device=device, dtype=torch.long),
                            target], 0)[None]
        attention_mask = torch.ones(sequence.shape[:2], device=device, dtype=torch.long)
        return backbone._forward_language_model(sequence, attention_mask, labels).loss

    manifest = {json.loads(line)["id"]: json.loads(line) for line in open(args.manifest)}
    labels = [json.loads(line) for line in open(args.labels)]
    labels = [row for row in labels if row["qid"] in manifest and (manifest[row["qid"]].get("options") or [])]
    wrong = [row for row in labels if not row["correct"]]
    right = [row for row in labels if row["correct"]]
    print(f"[correctness] labels: {len(right)} right / {len(wrong)} wrong "
          f"({100 * len(right) / max(len(labels), 1):.1f}% correct on the training manifest)", flush=True)

    random.shuffle(wrong)
    random.shuffle(right)
    rows = list(manifest.values())
    wrong_iter, right_iter, answer_iter = itertools.cycle(wrong), itertools.cycle(right), itertools.cycle(rows)

    router_params = list(router.head.parameters()) + list(router.conc.parameters())
    projection_params = [p for p in projection.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": router_params, "lr": args.router_lr},
        {"params": projection_params, "lr": args.proj_lr},
        {"params": backbone.lora_trainable_parameters(), "lr": args.lora_lr},
    ], weight_decay=0.01)
    trainable = router_params + projection_params + list(backbone.lora_trainable_parameters())
    print(f"[correctness] trainable: router head + concentration "
          f"{sum(p.numel() for p in router_params):,}, projector "
          f"{sum(p.numel() for p in projection_params):,}, LLM LoRA "
          f"{sum(p.numel() for p in backbone.lora_trainable_parameters()):,}", flush=True)

    step = 0
    n_decision = n_answer = 0
    optimizer.zero_grad()
    while step < args.steps:
        for _ in range(args.grad_accum):
            if random.random() < 0.5:
                label = next(wrong_iter) if random.random() < 0.5 else next(right_iter)
                row = manifest[label["qid"]]
                wave = load_audio_tensor(str(row["audio_path"]), audio_cfg)
                prompt = prompt_for_row({"question": row["question"], "options": row.get("options")}) \
                    + RECONSIDER.format(pred=label["pred"])
                prefix = torch.cat([
                    backbone.native_embeds(wave.squeeze(0).cpu().numpy(), prompt).to(dtype),
                    expert_tokens(wave, row["question"], row.get("options")),
                ], 0)
                (sequence_loss(prefix, "No" if label["correct"] else "Yes") / args.grad_accum).backward()
                n_decision += 1
            else:
                row = next(answer_iter)
                if not (row.get("options") and row.get("answer_letter")):
                    continue
                question = row["question"]
                if args.focus_aug and random.random() < args.focus_aug:
                    if focus_vocab is not None:
                        question = question + random.choice(focus_vocab)
                    elif args.focus == "expert":
                        question = question + EXPERT_FOCUS.get(str(row.get("expert")), "")
                wave = load_audio_tensor(str(row["audio_path"]), audio_cfg)
                # the LLM prompt keeps the focus; the router reads the unaugmented question
                prompt = prompt_for_row({"question": question, "options": row["options"]})
                prefix = torch.cat([
                    backbone.native_embeds(wave.squeeze(0).cpu().numpy(), prompt).to(dtype),
                    expert_tokens(wave, row["question"], row["options"]),
                ], 0)
                (sequence_loss(prefix, str(row["answer_letter"]).strip().upper()) / args.grad_accum).backward()
                n_answer += 1

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        optimizer.zero_grad()
        step += 1

        if step % args.log_every == 0:
            print(f"step {step:5d} | decision {n_decision} answer {n_answer}", flush=True)
            n_decision = n_answer = 0

        if step % args.save_every == 0 or step == args.steps:
            torch.save({
                "router_head": router.head.state_dict(),
                "router_conc": router.conc.state_dict(),
                "projection": projection.state_dict(),
                "llm_lora": backbone.lora_state_dict(),
                "step": step, "config": config, "router_model": checkpoint.get("router_model"),
                "route_signal": signal, "route_mix": mix,
            }, out / f"step_{step:06d}.ckpt")
            print(f"[correctness] saved step_{step:06d}.ckpt", flush=True)
    print("[correctness] done", flush=True)


if __name__ == "__main__":
    main()
