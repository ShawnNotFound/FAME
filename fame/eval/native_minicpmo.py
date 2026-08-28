"""Forced-choice scorer for MiniCPM-o 2.6. Imports nothing from `fame`.

MiniCPM-o packs audio into the embedding sequence itself: `MiniCPMO.forward` needs a pre-built
`data` dict and `generate` goes straight to sampling, so there is no `model(**inputs)` call that
yields answer-position logits. This reproduces `generate`'s prefix construction and stops one
step short of decoding:

    processor -> get_vllm_embedding -> get_omni_embedding -> llm(inputs_embeds=...)

Two loading details are load-bearing. `config.json` ships `init_audio=None`, so the Whisper
tower is not built unless it is asked for -- without `init_audio=True` the model loads text and
vision only and this would score a deaf model, which is asserted against below. And audio input
selects the TTS chat template in the official audio-understanding examples, so that template is
the default here; `--chat-template plain` measures the other configuration.

It runs under the transformers version the released remote code targets (4.48), not the one the
rest of this repository uses.
"""
from __future__ import annotations

import argparse
import collections
import json

import numpy as np
import torch
import torchaudio

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def prompt_for_row(row) -> str:
    options = list(row.get("options") or [])
    lines = "\n".join(f"{LETTERS[i]}. {option}" for i, option in enumerate(options))
    letters = ", ".join(LETTERS[: len(options)])
    return (f"Question: {row.get('question', '')}\nOptions:\n{lines}\n"
            f"Answer with only one option letter from: {letters}.")


def letter_token_ids(tokenizer, letters: str) -> dict[str, list[int]]:
    """Every plausible first-token id per letter.

    Tokenisers disagree about the leading space and about case, and scoring only one spelling
    biases the choice toward whichever letter happens to be spelled the way we guessed.
    """
    table: dict[str, list[int]] = {}
    for letter in letters:
        ids = set()
        for spelling in (letter, " " + letter, letter.lower(), " " + letter.lower(),
                         letter + ".", " " + letter + "."):
            try:
                encoded = tokenizer.encode(spelling, add_special_tokens=False)
            except Exception:
                continue
            if encoded:
                ids.add(int(encoded[0]))
        table[letter] = sorted(ids)
    return table


def load_wave(path: str, max_seconds: float) -> np.ndarray:
    wave, sr = torchaudio.load(str(path))
    wave = wave.mean(0, keepdim=True)
    if sr != 16000:
        wave = torchaudio.functional.resample(wave, sr, 16000)
    target = int(max_seconds * 16000)
    if wave.shape[-1] > target:
        start = (wave.shape[-1] - target) // 2
        wave = wave[..., start:start + target]
    return wave[0].numpy().astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="openbmb/MiniCPM-o-2_6")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--chat-template", default="tts", choices=("tts", "plain"))
    args = parser.parse_args()

    from transformers import AutoModel, AutoProcessor

    device = "cuda"
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    tokenizer = processor.tokenizer
    model = AutoModel.from_pretrained(
        args.model, trust_remote_code=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        init_vision=True, init_audio=True, init_tts=False, attn_implementation="sdpa",
    ).to(device).eval()
    if getattr(model, "apm", None) is None:
        raise SystemExit("[minicpmo] audio tower absent: this would score a deaf model")

    rows = [json.loads(line) for line in open(args.manifest)]
    if args.limit:
        rows = rows[: args.limit]
    table = letter_token_ids(tokenizer, LETTERS[: max(len(r.get("options") or []) for r in rows)])
    missing = [letter for letter, ids in table.items() if not ids]
    if missing:
        raise SystemExit(f"[minicpmo] no token id for letters {missing}: forced choice is broken")

    template = getattr(model, "default_tts_chat_template", None) if args.chat_template == "tts" else None
    counts = collections.Counter()
    with open(args.out, "w") as handle, torch.no_grad():
        for index, row in enumerate(rows, 1):
            wave = load_wave(row["audio_path"], args.max_seconds)
            messages = [{"role": "user", "content": "(<audio>./</audio>)\n" + prompt_for_row(row)}]
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, chat_template=template)
            inputs = processor([text], [[]], [[wave]], [[0]], return_tensors="pt").to(device)
            inputs.pop("image_sizes", None)
            data = {k: inputs[k] for k in ("input_ids", "audio_features", "audio_feature_lens",
                                           "image_bound", "audio_bounds", "spk_bounds",
                                           "pixel_values", "tgt_sizes") if k in inputs}
            embeds, _ = model.get_vllm_embedding(data)
            embeds = model.get_omni_embedding(data, input_embeddings=embeds,
                                              chunk_length=model.config.audio_chunk_length)
            outputs = model.llm(inputs_embeds=embeds, attention_mask=inputs.get("attention_mask"),
                                use_cache=False)
            log_probs = torch.log_softmax(outputs.logits[0, -1].float(), -1)
            allowed = LETTERS[: len(row.get("options") or [])]
            pred = max(allowed, key=lambda L: max(float(log_probs[i]) for i in table[L]))
            gold = str(row.get("answer_letter", "")).strip().upper()
            counts["n"] += 1
            counts["correct"] += int(pred == gold)
            handle.write(json.dumps({"qid": row.get("id"), "pred": pred, "gold": gold,
                                     "correct": pred == gold,
                                     "category": row.get("category", "ALL")}) + "\n")
            if index % 200 == 0:
                print(f"[minicpmo] {index}/{len(rows)} running "
                      f"{100 * counts['correct'] / counts['n']:.2f}%", flush=True)
    print(f"[minicpmo] ALL {100 * counts['correct'] / counts['n']:.2f}% (n={counts['n']})", flush=True)


if __name__ == "__main__":
    main()
