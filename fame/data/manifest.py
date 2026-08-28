from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

try:
    import torch
    from torch.utils.data import Dataset
except Exception:  # pragma: no cover - exercised only in minimal inspection envs
    torch = None

    class Dataset:  # type: ignore[no-redef]
        pass

from .audio import AudioPreprocessConfig, load_and_preprocess_audio


EXPERTS = ["event", "entity", "structure", "modifier", "relation"]
EXPERT_TO_ID = {name: idx for idx, name in enumerate(EXPERTS)}
ID_TO_EXPERT = {idx: name for name, idx in EXPERT_TO_ID.items()}
VALID_TASK_TYPES = {"classification", "qa", "vad", "boundary", "emotion", "relation"}


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_no}: {exc}") from exc
            validate_manifest_row(row, path=path, line_no=line_no)
            rows.append(row)
    return rows


def write_jsonl(rows: Iterable[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            validate_manifest_row(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate_manifest_row(
    row: dict[str, Any], path: Path | None = None, line_no: int | None = None
) -> None:
    where = f"{path}:{line_no}" if path and line_no else "manifest row"
    required = ("audio_path", "dataset", "expert", "task_type", "question")
    missing = [key for key in required if key not in row or row[key] in (None, "")]
    if missing:
        raise ValueError(f"{where} is missing required fields: {', '.join(missing)}")
    if row["expert"] not in EXPERT_TO_ID:
        raise ValueError(f"{where} has unknown expert {row['expert']!r}; expected {EXPERTS}")
    if row["task_type"] not in VALID_TASK_TYPES:
        raise ValueError(
            f"{where} has unknown task_type {row['task_type']!r}; expected {sorted(VALID_TASK_TYPES)}"
        )
    options = row.get("options")
    if options is not None and not isinstance(options, list):
        raise ValueError(f"{where} field 'options' must be a list when present")
    if "answer_letter" in row and row["answer_letter"] is not None:
        letter = str(row["answer_letter"]).strip().upper()
        if len(letter) != 1 or not ("A" <= letter <= "Z"):
            raise ValueError(f"{where} has invalid answer_letter {row['answer_letter']!r}")


def normalize_answer(row: dict[str, Any]) -> str:
    if row.get("answer_letter"):
        letter = str(row["answer_letter"]).strip().upper()
        options = row.get("options") or []
        index = ord(letter) - ord("A")
        if 0 <= index < len(options):
            return str(options[index])
        return letter
    return str(row.get("answer", ""))


class AudioManifestDataset(Dataset):
    """Dataset over a unified JSONL manifest.

    Rows remain available in the returned sample under ``metadata`` so downstream
    metrics can stay dataset-aware without re-reading the JSONL file.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        audio_config: AudioPreprocessConfig | dict[str, Any] | None = None,
        split: str = "train",
        load_audio: bool = True,
        limit: int | None = None,
        root_dir: str | Path | None = None,
        target_expert: str | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.rows = load_jsonl(self.manifest_path)
        if target_expert:
            if target_expert not in EXPERT_TO_ID:
                raise ValueError(f"Unknown target_expert {target_expert!r}")
            self.rows = [row for row in self.rows if row["expert"] == target_expert]
        if limit is not None:
            self.rows = self.rows[: int(limit)]
        self.split = split
        self.load_audio = load_audio
        self.root_dir = Path(root_dir) if root_dir is not None else self.manifest_path.parent
        if isinstance(audio_config, AudioPreprocessConfig):
            self.audio_config = audio_config
        else:
            self.audio_config = AudioPreprocessConfig.from_dict(audio_config or {})

    def __len__(self) -> int:
        return len(self.rows)

    def resolve_audio_path(self, audio_path: str | Path) -> Path:
        path = Path(audio_path)
        if path.is_absolute():
            return path
        direct = Path.cwd() / path
        if direct.exists():
            return direct
        return self.root_dir / path

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = dict(self.rows[index])
        sample: dict[str, Any] = {
            "id": row.get("id", f"{self.manifest_path.stem}-{index}"),
            "metadata": row,
            "audio_path": str(self.resolve_audio_path(row["audio_path"])),
            "dataset": row["dataset"],
            "expert": row["expert"],
            "expert_id": EXPERT_TO_ID[row["expert"]],
            "task_type": row["task_type"],
            "question": row["question"],
            "options": row.get("options"),
            "answer": normalize_answer(row),
            "answer_letter": row.get("answer_letter"),
            "label": row.get("label"),
            "timestamps": row.get("timestamps"),
            "duration": row.get("duration"),
            "sample_rate": row.get("sample_rate"),
        }
        if self.load_audio:
            crop_mode = (
                self.audio_config.crop_mode_train
                if self.split == "train"
                else self.audio_config.crop_mode_eval
            )
            audio = load_and_preprocess_audio(
                sample["audio_path"], self.audio_config, crop_mode=crop_mode
            )
            sample["audio"] = audio.waveform
            sample["audio_num_samples"] = audio.num_samples
            sample["sample_rate"] = audio.sample_rate
            sample["duration"] = audio.duration
        return sample

