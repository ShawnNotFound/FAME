"""Low level, part 1: aspect expert training.

Five adapters sit on one frozen copy of the host LALM's audio encoder. Each is routed to by an
oracle -- the aspect label of the row it is training on -- so every adapter only ever sees its
own corpus, and each carries an auxiliary classification head over that corpus's label set. The
objective is the answer loss through the frozen LALM plus ``losses.lambda_aux`` times that
classification loss; the projector that turns expert features into ``num_audio_tokens`` LLM
tokens is trained here too. The auxiliary heads are discarded after this stage.

    python -m fame.training.train_stage1 --config configs/stage1_qwen2audio.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW

from fame.models.moe_encoder import AudioMoEEncoder
from fame.models.projection import AudioProjection
from fame.training.checkpointing import save_stage1_checkpoint, trainable_parameter_count
from fame.training.common import build_audio_dataloader, build_backbone, move_batch_to_device
from fame.training.config import load_config, require_keys, save_config, set_seed
from fame.training.losses import compute_total_loss


def forward_loss(moe_encoder, projection, backbone, batch, loss_cfg) -> dict[str, torch.Tensor]:
    moe_outputs = moe_encoder(batch["audio"], expert_ids=batch["expert_ids"])
    projected = projection(moe_outputs["features"])
    llm_outputs = backbone(projected, batch["prompts"], batch["targets"])
    _, terms = compute_total_loss(llm_outputs["loss"], moe_outputs, batch, loss_cfg)
    return terms


@torch.no_grad()
def evaluate(moe_encoder, projection, backbone, loader, loss_cfg, device) -> dict[str, float]:
    moe_encoder.eval()
    projection.eval()
    totals: dict[str, float] = defaultdict(float)
    count = 0
    for batch in loader:
        terms = forward_loss(moe_encoder, projection, backbone, move_batch_to_device(batch, device), loss_cfg)
        for key, value in terms.items():
            totals[key] += float(value.detach().float().cpu())
        count += 1
    moe_encoder.train()
    projection.train()
    return {f"val/{key}": value / max(count, 1) for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--hf-token", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    require_keys(config, ["model", "data", "audio", "moe", "projector", "losses", "training"])
    set_seed(int(config.get("seed", 1234)))
    device = torch.device("cuda")

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, output_dir / "config.yaml")

    train_loader = build_audio_dataloader(config, "train")
    val_loader = build_audio_dataloader(config, "val") if config["data"].get("val_manifest") else None

    backbone = build_backbone(
        config["model"], device, args.hf_token,
        gradient_checkpointing=bool(config["model"].get("gradient_checkpointing", True)))
    moe_encoder = AudioMoEEncoder(config["moe"]).to(device)
    projection = AudioProjection.from_config(config["projector"], output_size=int(backbone.hidden_size)).to(device)
    moe_encoder.train()
    projection.train()

    training = config["training"]
    optimizer = AdamW(
        list(moe_encoder.parameters()) + list(projection.parameters()),
        lr=float(training.get("learning_rate", 1e-4)),
        weight_decay=float(training.get("weight_decay", 0.01)),
    )
    print(f"[stage1] trainable parameters: {trainable_parameter_count(moe_encoder, projection):,}", flush=True)

    max_steps = int(training["max_steps"])
    grad_accum = int(training.get("gradient_accumulation_steps", 1))
    max_grad_norm = float(training.get("max_grad_norm", 1.0))
    log_every = int(config.get("logging", {}).get("log_every_steps", 10))
    save_every = int(training.get("save_every_steps", 1000))
    loss_cfg = config["losses"]

    metrics_path = output_dir / "metrics.jsonl"
    running: dict[str, float] = defaultdict(float)
    seen = 0
    step = 0
    started = time.time()
    optimizer.zero_grad()
    data_iterator = iter(train_loader)
    while step < max_steps:
        for _ in range(grad_accum):
            try:
                batch = next(data_iterator)
            except StopIteration:
                data_iterator = iter(train_loader)
                batch = next(data_iterator)
            terms = forward_loss(moe_encoder, projection, backbone,
                                 move_batch_to_device(batch, device), loss_cfg)
            (terms["total"] / grad_accum).backward()
            for key, value in terms.items():
                running[key] += float(value.detach().float().cpu())
            seen += 1
        torch.nn.utils.clip_grad_norm_(
            list(moe_encoder.parameters()) + list(projection.parameters()), max_grad_norm)
        optimizer.step()
        optimizer.zero_grad()
        step += 1

        if step % log_every == 0:
            line = " ".join(f"{key} {value / seen:.4f}" for key, value in sorted(running.items()))
            print(f"step {step:5d} | {line} | {(time.time() - started) / 60:.1f} min", flush=True)
            running.clear()
            seen = 0

        if step % save_every == 0 or step == max_steps:
            record: dict[str, Any] = {"step": step}
            if val_loader is not None:
                record.update(evaluate(moe_encoder, projection, backbone, val_loader, loss_cfg, device))
                print(f"[stage1] step {step}: " + " ".join(f"{k} {v:.4f}" for k, v in record.items()
                                                           if k != "step"), flush=True)
            path = save_stage1_checkpoint(output_dir, moe_encoder, projection, optimizer, step, config)
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print(f"[stage1] saved {path}", flush=True)
    print("[stage1] done", flush=True)


if __name__ == "__main__":
    main()
