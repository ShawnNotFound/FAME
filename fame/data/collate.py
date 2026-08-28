from __future__ import annotations

from typing import Any

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


OPTION_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def build_prompt(question: str, options: list[str] | None = None) -> str:
    if options:
        option_lines = "\n".join(
            f"{OPTION_LETTERS[index]}. {option}" for index, option in enumerate(options)
        )
        return (
            f"Question: {question}\n"
            f"Options:\n{option_lines}\n"
            "Answer with only A, B, C, or D."
        )
    return f"Question: {question}\nAnswer briefly."


class AudioMoECollator:
    def __init__(self, target_format: str = "auto") -> None:
        if target_format not in {"auto", "answer_letter", "answer_text"}:
            raise ValueError("target_format must be auto, answer_letter, or answer_text")
        self.target_format = target_format

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        if torch is None:
            raise ImportError("PyTorch is required for collation.")
        if not samples:
            raise ValueError("Cannot collate an empty batch")

        audios = [sample["audio"].squeeze(0) for sample in samples]
        audio = torch.nn.utils.rnn.pad_sequence(audios, batch_first=True)
        audio = audio.unsqueeze(1)
        labels = [sample.get("label") for sample in samples]

        batch = {
            "ids": [sample["id"] for sample in samples],
            "audio": audio,
            "audio_paths": [sample["audio_path"] for sample in samples],
            "experts": [sample["expert"] for sample in samples],
            "expert_ids": torch.tensor([sample["expert_id"] for sample in samples], dtype=torch.long),
            "task_types": [sample["task_type"] for sample in samples],
            "questions": [sample["question"] for sample in samples],
            "options": [sample.get("options") for sample in samples],
            "prompts": [
                build_prompt(sample["question"], sample.get("options")) for sample in samples
            ],
            "targets": [self._target(sample) for sample in samples],
            "answer_letters": [sample.get("answer_letter") for sample in samples],
            "answers": [sample.get("answer") for sample in samples],
            "labels_raw": labels,
            "timestamps": [sample.get("timestamps") for sample in samples],
            "metadata": [sample["metadata"] for sample in samples],
        }
        if all(label is not None and _is_int_like(label) for label in labels):
            batch["labels"] = torch.tensor([int(label) for label in labels], dtype=torch.long)
        return batch

    def _target(self, sample: dict[str, Any]) -> str:
        if self.target_format == "answer_letter":
            return str(sample.get("answer_letter") or sample.get("answer") or "")
        if self.target_format == "answer_text":
            return str(sample.get("answer") or sample.get("answer_letter") or "")
        if sample.get("answer_letter"):
            return str(sample["answer_letter"]).strip().upper()
        return str(sample.get("answer") or "")


def _is_int_like(value: Any) -> bool:
    try:
        int(value)
        return True
    except (TypeError, ValueError):
        return False

