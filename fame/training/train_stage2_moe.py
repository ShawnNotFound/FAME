"""Low level part 2 and mid level: soft-MoE routing, projector, and LLM LoRA.

The LLM sees ``[native audio+text prefix, 32 blended expert tokens, answer]``. The router takes
only the question text and emits five expert weights; the MoE encoder blends the five adapters'
outputs with them; the projector turns the blend into 32 LLM tokens.

Trainable here: the router head and its concentration head, the projector, and -- with
``--lora`` -- LoRA adapters on the host LLM. Frozen: the router LM, the audio tower, the native
path and the expert adapters.

Objective: the answer cross-entropy, plus ``--lambda-aux`` times a five-way cross-entropy that
supervises the router directly with the expert each synthetic question targets.

Focus augmentation appends the aspect expert named by the row's label to the question with
probability ``--focus-aug``. The router reads the unaugmented question, as it does at inference.

    # low level: routing and the projector, LLM frozen
    python -m fame.training.train_stage2_moe --config CFG --out RUN --focus-aug 0

    # mid level: + LLM LoRA and expert-level focus augmentation
    python -m fame.training.train_stage2_moe --config CFG --out RUN --lora
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from fame.data.manifest import EXPERT_TO_ID, EXPERTS
from fame.eval.forced_choice import encode_text, prompt_for_row
from fame.models.router import (
    DEFAULT_ROUTER_LM,
    MIXES,
    SIGNALS,
    QuestionRouter,
    RouterInputConfig,
    build_router_texts,
    describe,
)
from fame.training.common import (
    build_audio_dataloader,
    freeze_module,
    load_stage1_modules,
    move_batch_to_device,
)
from fame.training.config import load_config, set_seed

# Expert-level focus augmentation: the aspect expert named by the row's label, appended to the
# question, e.g. "What instrument produces the melody at the beginning of the clip? Focus on
# Entity."
EXPERT_FOCUS = {
    "event": " Focus on Event.",
    "entity": " Focus on Entity.",
    "structure": " Focus on Structure.",
    "modifier": " Focus on Modifier.",
    "relation": " Focus on Relation.",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--router-model", default=DEFAULT_ROUTER_LM)
    parser.add_argument("--router-questions", default=None,
                        help="synthetic question set carrying the target expert per question; "
                             "required for the text router, unused by the other routing signals")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--router-lr", type=float, default=3e-4)
    parser.add_argument("--proj-lr", type=float, default=1e-5)
    parser.add_argument("--lora-lr", type=float, default=5e-6)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora", action="store_true", help="train LoRA adapters on the host LLM")
    parser.add_argument("--lambda-aux", type=float, default=0.1,
                        help="weight of the direct routing supervision")
    parser.add_argument("--focus-aug", type=float, default=1.0,
                        help="probability of appending the gold expert's focus to the question")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=None, help="override the config seed")
    parser.add_argument("--router-device", default=None,
                        help="place the frozen router LM, experts and projector on a second GPU")
    parser.add_argument("--init-ckpt", default=None,
                        help="continue from an earlier stage-2 checkpoint instead of a fresh start")
    parser.add_argument("--route-signal", default="text", choices=list(SIGNALS),
                        help="baseline comparison: what the router reads")
    parser.add_argument("--route-mix", default="conc", choices=list(MIXES),
                        help="baseline comparison: how router scores become expert weights")
    parser.add_argument("--lambda-lb", type=float, default=0.0,
                        help="Switch/GShard load-balancing loss weight (0 = off, as in FAME)")
    parser.add_argument("--lb-anneal", action="store_true",
                        help="decay --lambda-lb linearly to 0 over --steps, as UniMoE does")
    return parser.parse_args()


def routing_supervision_batches(path: str, batch_size: int = 16):
    rows = [json.loads(line) for line in open(path)]
    rows = [row for row in rows if row.get("expert") in EXPERT_TO_ID]
    while True:
        random.shuffle(rows)
        for i in range(0, len(rows), batch_size):
            chunk = rows[i:i + batch_size]
            yield ({"questions": [r["question"] for r in chunk],
                    "options": [r.get("options") for r in chunk]},
                   torch.tensor([EXPERT_TO_ID[r["expert"]] for r in chunk], dtype=torch.long))


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    config = load_config(args.config)
    seed = int(args.seed) if args.seed is not None else int(config.get("seed", 1234))
    set_seed(seed)

    stage1_config, _, backbone, moe_encoder, projection = load_stage1_modules(config, device)
    freeze_module(backbone, True)
    freeze_module(moe_encoder, True)
    freeze_module(projection, False)
    backbone.eval()
    moe_encoder.eval()
    projection.train()

    router_device = torch.device(args.router_device) if args.router_device else device
    router = QuestionRouter(
        args.router_model, signal=args.route_signal, mix=args.route_mix,
        audio_dim=int(backbone.input_embeddings.weight.shape[1]),
    ).to(router_device)
    router.train()
    print(f"[stage2] ROUTE {describe(args.route_signal, args.route_mix)}", flush=True)

    init_ckpt = None
    if args.init_ckpt:
        init_ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        if str(init_ckpt.get("route_mix", args.route_mix)) != args.route_mix:
            raise SystemExit(f"--init-ckpt was trained as route_mix={init_ckpt['route_mix']!r} "
                             f"but this run declares --route-mix {args.route_mix!r}")
        projection.load_state_dict(init_ckpt["projection"])
        router.head.load_state_dict(init_ckpt["router_head"])
        router.conc.load_state_dict(init_ckpt.get("router_conc") or {})
        print(f"[stage2] continuing from {args.init_ckpt} (step {init_ckpt.get('step')})", flush=True)

    if args.router_device:
        moe_encoder.to(router_device)
        projection.to(router_device)
    # EXPERTS is the canonical taxonomy order; the encoder may hold its adapters in another one
    perm = torch.tensor([EXPERTS.index(name) for name in moe_encoder.expert_names], device=router_device)
    input_cfg = RouterInputConfig.from_dict(config.get("router_input"))

    router_params = list(router.head.parameters()) + list(router.conc.parameters())
    param_groups = [
        {"params": router_params, "lr": args.router_lr},
        {"params": [p for p in projection.parameters() if p.requires_grad], "lr": args.proj_lr},
    ]
    if args.lora:
        n_lora = backbone.apply_lora({"enabled": True, "r": args.lora_r, "alpha": args.lora_r * 2,
                                      "dropout": 0.05,
                                      "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]})
        param_groups.append({"params": backbone.lora_trainable_parameters(), "lr": args.lora_lr})
        print(f"[stage2] LLM LoRA: {n_lora:,} trainable parameters @ lr {args.lora_lr}", flush=True)
        if init_ckpt is not None and "llm_lora" in init_ckpt:
            backbone.load_lora_state_dict(init_ckpt["llm_lora"])
            print("[stage2] LoRA continued from --init-ckpt", flush=True)
    elif init_ckpt is not None and "llm_lora" in init_ckpt:
        raise SystemExit("--init-ckpt carries a trained LoRA but this run has no --lora, so that "
                         "LoRA would be silently dropped")
    print(f"[stage2] trainable router head + concentration: "
          f"{sum(p.numel() for p in router_params):,} | focus-aug p={args.focus_aug}", flush=True)

    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
    clip_params = list(projection.parameters()) + router_params

    embed = backbone.input_embeddings
    dtype = embed.weight.dtype
    eos = int(getattr(backbone.tokenizer, "eos_token_id", 0) or 0)

    loader = build_audio_dataloader(config, "train")
    data_iterator = itertools.cycle(loader)
    aux_iterator = None
    if args.route_signal == "text":
        if not args.router_questions:
            raise SystemExit("--router-questions is required for the text router")
        aux_iterator = routing_supervision_batches(args.router_questions)
        print(f"[stage2] routing supervision: {args.router_questions} "
              f"@ lambda_aux={args.lambda_aux}", flush=True)
    else:
        # a gate with no text input cannot read the synthetic question set, so the same
        # cross-entropy at the same weight is applied to the signal it can read: the row's own label
        print(f"[stage2] routing supervision: this batch's aspect label "
              f"@ lambda_aux={args.lambda_aux}", flush=True)

    # Switch/GShard balancing loss, adapted to batch_size 1. The published form is
    # E * sum_e f_e * P_e, with f_e the fraction of the batch dispatched to expert e. One sample
    # per micro-step makes f one-hot, so it is replaced by an EMA over recent micro-steps; the
    # differentiable factor P_e is unchanged.
    lb_fraction = torch.full((5,), 1.0 / 5, device=device)

    step = 0
    answer_sum = conc_sum = aux_sum = aux_hit = lb_sum = 0.0
    usage = torch.zeros(5, device=device)
    n_micro = 0
    optimizer.zero_grad()
    while step < args.steps:
        for _ in range(args.grad_accum):
            batch = move_batch_to_device(next(data_iterator), device)
            base_question = batch["questions"][0]
            question = base_question
            if args.focus_aug and random.random() < args.focus_aug:
                gold_expert = str(batch["experts"][0]) if batch.get("experts") else None
                question = base_question + EXPERT_FOCUS.get(gold_expert, "")

            # the router reads the unaugmented question, as at inference
            router_texts = build_router_texts(
                {"questions": [base_question], "options": batch["options"]}, input_cfg)
            wave = batch["audio"][0].squeeze(0).cpu().numpy()
            prompt = prompt_for_row({"question": question, "options": batch["options"][0]})

            native = backbone.native_embeds(wave, prompt).to(dtype)
            audio_summary = getattr(backbone, "last_audio_summary", None)
            logits, probs, conc = router(router_texts, router_device, audio_summary=audio_summary)

            probs_encoder_order = probs.index_select(1, perm).to(batch["audio"].dtype)
            # the per-token gate conditions on the router logits, which must be permuted too or
            # its prompt-aware bias points at a different expert than the mixing weights
            token_gate = (lambda stacked: router.token_weights(stacked, logits.index_select(1, perm))) \
                if args.route_mix == "token_topk" else None
            features = moe_encoder(batch["audio"][0:1].to(router_device),
                                   routing_probs=probs_encoder_order, token_gate=token_gate)["features"]
            expert_tokens = projection(features)[0].to(device).to(dtype)

            target = torch.tensor(encode_text(backbone.tokenizer, batch["targets"][0]) + [eos], device=device)
            sequence = torch.cat([native, expert_tokens, embed(target).to(dtype)], 0)[None]
            labels = torch.cat([
                torch.full((native.shape[0] + expert_tokens.shape[0],), -100, device=device, dtype=torch.long),
                target,
            ], 0)[None]
            attention_mask = torch.ones(sequence.shape[:2], device=device, dtype=torch.long)
            answer_loss = backbone._forward_language_model(sequence, attention_mask, labels).loss

            if args.route_signal == "text":
                aux_batch, aux_target = next(aux_iterator)
                aux_logits, _, _ = router(build_router_texts(aux_batch, input_cfg), router_device)
                aux = F.cross_entropy(aux_logits, aux_target.to(router_device)).to(device)
                aux_hit += float((aux_logits.argmax(-1) == aux_target.to(router_device)).float().mean())
            else:
                gold_expert = str(batch["experts"][0]) if batch.get("experts") else None
                aux = (F.cross_entropy(logits, torch.tensor([EXPERT_TO_ID[gold_expert]], device=router_device)).to(device)
                       if gold_expert in EXPERT_TO_ID else torch.zeros((), device=device))
            loss = answer_loss + args.lambda_aux * aux
            aux_sum += float(aux)

            if args.lambda_lb > 0:
                lb = 5.0 * (lb_fraction * probs[0].to(device)).sum()
                weight = args.lambda_lb * (1.0 - step / args.steps) if args.lb_anneal else args.lambda_lb
                loss = loss + weight * lb
                lb_sum += float(lb)
                with torch.no_grad():
                    hot = torch.zeros(5, device=device).scatter_(0, probs[0].argmax().to(device), 1.0)
                    lb_fraction = 0.98 * lb_fraction + 0.02 * hot

            (loss / args.grad_accum).backward()
            answer_sum += float(answer_loss)
            conc_sum += float(conc.mean())
            usage += probs.detach()[0].to(device)
            n_micro += 1

        torch.nn.utils.clip_grad_norm_(clip_params, 1.0)
        optimizer.step()
        optimizer.zero_grad()
        step += 1

        if step % args.log_every == 0:
            mass = (usage / usage.sum()).cpu().tolist()
            print(f"step {step:5d} | answer {answer_sum / n_micro:.4f} | conc {conc_sum / n_micro:.2f} | "
                  f"expert_mass {[round(x, 2) for x in mass]} ({EXPERTS}) | "
                  f"aux {aux_sum / n_micro:.4f}"
                  + (f" acc {aux_hit / n_micro:.3f}" if args.route_signal == "text" else "")
                  + (f" | lb {lb_sum / n_micro:.4f}" if args.lambda_lb > 0 else ""), flush=True)
            answer_sum = conc_sum = aux_sum = aux_hit = lb_sum = 0.0
            usage = torch.zeros(5, device=device)
            n_micro = 0

        if step % args.save_every == 0 or step == args.steps:
            lora_state = backbone.lora_state_dict() if args.lora else {}
            if lora_state and not any(float(v.float().abs().max()) > 0
                                      for k, v in lora_state.items() if "lora_B" in k):
                # lora_B starts at zero, so an all-zero B means no gradient ever reached the
                # adapter and the LoRA is a mathematical no-op
                raise SystemExit(f"[stage2] every lora_B is still zero at step {step}: "
                                 "the LoRA is not training, refusing to save a no-op")
            torch.save({
                "router_head": router.head.state_dict(),
                "router_conc": router.conc.state_dict(),
                "projection": projection.state_dict(),
                **({"llm_lora": lora_state} if args.lora else {}),
                "step": step, "config": config, "router_model": args.router_model,
                # the routing rule travels with the weights, so a later stage cannot disagree
                # with the checkpoint about which rule it is carrying
                "route_signal": args.route_signal, "route_mix": args.route_mix,
            }, out / f"step_{step:06d}.ckpt")
            print(f"[stage2] saved step_{step:06d}.ckpt", flush=True)
    print("[stage2] done", flush=True)


if __name__ == "__main__":
    main()
