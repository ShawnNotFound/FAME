"""Hard-matching forced-choice inference.

The prompt and its candidate options go through the language model in a single forward pass;
the final-position logits are log-softmaxed over the vocabulary and the highest-scoring answer
token among the candidate letters is the prediction. Both the bare letter and the
leading-space variant are scored, because tokenizers differ on which of the two is a single
token, and a letter that tokenises to several pieces is scored by teacher forcing.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

OPTION_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def encode_text(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(token_id) for token_id in ids]


def prompt_for_row(row: dict[str, Any]) -> str:
    options = list(row.get("options") or [])
    option_lines = "\n".join(f"{OPTION_LETTERS[i]}. {option}" for i, option in enumerate(options))
    letters = ", ".join(OPTION_LETTERS[: len(options)])
    return (
        f"Question: {row.get('question', '')}\n"
        f"Options:\n{option_lines}\n"
        f"Answer with only one option letter from: {letters}."
    )


def audio_prompt_for_qwen(processor: Any, prompt: str) -> str:
    audio_bos = getattr(processor, "audio_bos_token", "<|audio_bos|>")
    audio_token = getattr(processor, "audio_token", "<|AUDIO|>")
    audio_eos = getattr(processor, "audio_eos_token", "<|audio_eos|>")
    return f"{audio_bos}{audio_token}{audio_eos}\n{prompt}"


def token_variant(tokenizer: Any, text: str) -> dict[str, Any]:
    ids = encode_text(tokenizer, text)
    return {"text": text, "token_ids": ids, "single_token": len(ids) == 1}


def build_answer_token_table(tokenizer: Any, letters: str) -> dict[str, Any]:
    return {
        letter: {"variants": [token_variant(tokenizer, letter), token_variant(tokenizer, f" {letter}")]}
        for letter in letters
    }


def forward_language_model(model_wrapper: Any, input_embeds: torch.Tensor, attention_mask: torch.Tensor) -> Any:
    """Run the host LLM over pre-built embeddings.

    Some backbones cannot be called through their top-level forward with `inputs_embeds`
    (Gemma-3n drops its per-layer AltUp inputs and mis-builds its sliding-window mask), so they
    set `prefers_wrapper_forward` and supply their own path.
    """
    if getattr(model_wrapper, "prefers_wrapper_forward", False):
        return model_wrapper._forward_language_model(input_embeds, attention_mask, None)
    kwargs = {"inputs_embeds": input_embeds, "attention_mask": attention_mask, "use_cache": False}
    try:
        return model_wrapper.model(**kwargs)
    except TypeError as exc:
        language_model = getattr(model_wrapper.model, "language_model", None)
        if language_model is None:
            raise exc
        return language_model(**kwargs)


def score_multitoken_variant(model_wrapper: Any, prefix_embeds: torch.Tensor, token_ids: list[int]) -> float:
    if not token_ids:
        return float("-inf")
    embed = model_wrapper.input_embeddings
    device = prefix_embeds.device
    tokens = torch.tensor(token_ids, device=device, dtype=torch.long)
    sequence = torch.cat([prefix_embeds.to(embed.weight.dtype), embed(tokens).to(embed.weight.dtype)], 0)[None]
    attention_mask = torch.ones(sequence.shape[:2], device=device, dtype=torch.long)
    logits = forward_language_model(model_wrapper, sequence, attention_mask).logits.float()[0]
    prefix_len = prefix_embeds.shape[0]
    return sum(
        float(F.log_softmax(logits[prefix_len + offset - 1], dim=-1)[int(token_id)].item())
        for offset, token_id in enumerate(token_ids)
    )


def score_letter_logits(
    model_wrapper: Any,
    log_probs: torch.Tensor,
    prefix_embeds: torch.Tensor,
    token_table: dict[str, Any],
    allowed_letters: str,
) -> dict[str, Any]:
    letter_scores: dict[str, float] = {}
    for letter in allowed_letters:
        scored = [
            (float(log_probs[variant["token_ids"][0]].item()), variant["text"])
            for variant in token_table[letter]["variants"]
            if variant["single_token"]
        ]
        if not scored:
            scored = [
                (score_multitoken_variant(model_wrapper, prefix_embeds, variant["token_ids"]), variant["text"])
                for variant in token_table[letter]["variants"]
            ]
        letter_scores[letter] = max(scored, key=lambda item: item[0])[0]
    pred_letter = max(letter_scores, key=letter_scores.get)
    ordered = sorted(letter_scores.values(), reverse=True)
    probs = _softmax_dict(letter_scores)
    return {
        "pred_letter": pred_letter,
        "letter_logprobs": letter_scores,
        "entropy": -sum(p * math.log(max(p, 1e-12)) for p in probs.values()),
        "margin": ordered[0] - ordered[1] if len(ordered) > 1 else 0.0,
    }


def _softmax_dict(log_scores: dict[str, float]) -> dict[str, float]:
    top = max(log_scores.values())
    exps = {key: math.exp(value - top) for key, value in log_scores.items()}
    total = sum(exps.values())
    return {key: value / total for key, value in exps.items()}
