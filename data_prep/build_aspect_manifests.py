"""Build the aspect-labelled Stage 1 manifests from the raw corpora.

One inventory file (configs/dataset_inventory.yaml) names every source and where it lives; this
turns each into multiple-choice rows tagged with the aspect it supervises, assigns each row an
integer class within its aspect's label set, and writes the train/val split plus a report
carrying the per-aspect class counts that `moe.aux_num_labels` in the Stage 1 config must match.

    python data_prep/build_aspect_manifests.py --inventory configs/dataset_inventory.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import yaml

from fame.data.manifest import EXPERTS, write_jsonl


AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
OPTION_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

STRUCTURE_OPTIONS = [
    "no annotated active region",
    "one annotated active region",
    "two annotated active regions",
    "three or more annotated active regions",
]

FALLBACK_DISTRACTORS = [
    "background noise",
    "speech",
    "music",
    "environmental sound",
    "percussive sound",
    "silence",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build true Stage 1 manifests/configs for the five Audio MoE experts."
    )
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, default=None)
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Build from available sources instead of failing when an enabled source is missing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inventory_path = args.inventory.resolve()
    inventory = load_inventory(inventory_path)
    base_dir = inventory_path.parent

    output_cfg = inventory.get("output", {}) or {}
    manifest_dir = resolve_output_path(
        args.manifest_dir or output_cfg.get("manifest_dir") or "data/aspect",
        base_dir,
    )
    run_root = resolve_output_path(
        args.run_root
        or output_cfg.get("run_root")
        or "runs/stage1",
        base_dir,
    )

    report: dict[str, Any] = {
        "inventory": str(inventory_path),
        "manifest_dir": str(manifest_dir),
        "run_root": str(run_root),
        "enabled_sources": [],
        "missing_sources": [],
        "source_counts": {},
    }

    source_errors = validate_inventory_paths(inventory, base_dir)
    report["missing_sources"] = source_errors
    manifest_dir.mkdir(parents=True, exist_ok=True)
    if source_errors and not args.allow_missing:
        write_reports(report, manifest_dir)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        raise SystemExit(2)

    if args.preflight_only:
        write_reports(report, manifest_dir)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    rng = random.Random(int(inventory.get("seed", 1234)))
    val_fraction = float(inventory.get("val_fraction", 0.1))

    expert_rows: dict[str, list[dict[str, Any]]] = {expert: [] for expert in EXPERTS}
    source_builders = {
        "esc50": build_esc50_rows,
        "audioset": build_audioset_rows,
        "voxceleb": build_voxceleb_rows,
        "mir": build_instrument_rows,
        "dcase": build_boundary_rows,
        "vad": build_boundary_rows,
        "iemocap": build_iemocap_rows,
    }
    for source_name, source_cfg in (inventory.get("sources", {}) or {}).items():
        if not source_enabled(source_cfg):
            continue
        if any(error["source"] == source_name for error in source_errors):
            continue
        builder = source_builders.get(source_name)
        if builder is None:
            report["notes"].append(f"Unknown source {source_name!r}; skipped.")
            continue
        rows = builder(source_name, source_cfg or {}, base_dir)
        rows = apply_max_rows(rows, source_cfg, rng)
        rows = add_classification_mcq(rows, rng)
        for row in rows:
            expert_rows[row["expert"]].append(row)
        report["enabled_sources"].append(source_name)
        report["source_counts"][source_name] = len(rows)

    train_by_expert: dict[str, list[dict[str, Any]]] = {}
    val_by_expert: dict[str, list[dict[str, Any]]] = {}
    for expert, rows in expert_rows.items():
        train_by_expert[expert], val_by_expert[expert] = split_rows(rows, val_fraction, rng)

    relation_cfg = inventory.get("relation", {}) or {}
    if source_enabled(relation_cfg):
        if not train_by_expert["event"]:
            report["missing_sources"].append(
                {
                    "source": "relation",
                    "field": "event source rows",
                    "path": "",
                    "reason": "Relation generation requires event rows from ESC-50 or AudioSet.",
                }
            )
        else:
            relation_train, relation_val = build_relation_rows(
                train_by_expert["event"],
                val_by_expert["event"] or train_by_expert["event"],
                relation_cfg,
                base_dir,
                rng,
            )
            train_by_expert["relation"].extend(relation_train)
            val_by_expert["relation"].extend(relation_val)
            report["enabled_sources"].append("relation")
            report["source_counts"]["relation_train"] = len(relation_train)
            report["source_counts"]["relation_val"] = len(relation_val)

    label_maps = build_label_maps(train_by_expert, val_by_expert)
    assign_numeric_labels(train_by_expert, label_maps)
    assign_numeric_labels(val_by_expert, label_maps)

    for expert in EXPERTS:
        write_jsonl(train_by_expert[expert], manifest_dir / f"{expert}_train_manifest.jsonl")
        write_jsonl(val_by_expert[expert], manifest_dir / f"{expert}_val_manifest.jsonl")

    stage1_train = [row for expert in EXPERTS for row in train_by_expert[expert]]
    stage1_val = [row for expert in EXPERTS for row in val_by_expert[expert]]
    write_jsonl(stage1_train, manifest_dir / "stage1_train_manifest.jsonl")
    write_jsonl(stage1_val, manifest_dir / "stage1_val_manifest.jsonl")

    report["expert_counts"] = {
        expert: {"train": len(train_by_expert[expert]), "val": len(val_by_expert[expert])}
        for expert in EXPERTS
    }
    report["aux_num_labels"] = {
        expert: max(2, len(labels)) for expert, labels in label_maps.items()
    }
    report["total_train_rows"] = len(stage1_train)
    report["total_val_rows"] = len(stage1_val)
    write_reports(report, manifest_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))


def load_inventory(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Inventory not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def resolve_output_path(value: str | Path, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    repo_root = find_repo_root(base_dir)
    return (repo_root / path).resolve()


def resolve_data_path(value: Any, base_dir: Path) -> Path | None:
    if value in (None, ""):
        return None
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def find_repo_root(start: Path) -> Path:
    for path in [start, *start.parents]:
        if (path / "pyproject.toml").exists() and (path / "src").exists():
            return path
    return Path.cwd()


def source_enabled(source_cfg: Any) -> bool:
    if not source_cfg:
        return False
    return bool(source_cfg.get("enabled", True))


def validate_inventory_paths(inventory: dict[str, Any], base_dir: Path) -> list[dict[str, str]]:
    required_fields = {
        "esc50": ["metadata_csv", "audio_dir"],
        "audioset": ["metadata_csv", "audio_root"],
        "voxceleb": ["root"],
        "mir": ["metadata_csv", "audio_root"],
        "dcase": ["metadata", "audio_root"],
        "vad": ["metadata", "audio_root"],
        "iemocap": ["metadata_csv", "audio_root"],
    }
    errors: list[dict[str, str]] = []
    for source_name, source_cfg in (inventory.get("sources", {}) or {}).items():
        if not source_enabled(source_cfg):
            continue
        for field in required_fields.get(source_name, []):
            path = resolve_data_path(source_cfg.get(field), base_dir)
            if path is None:
                errors.append(
                    {
                        "source": source_name,
                        "field": field,
                        "path": "",
                        "reason": "path is not set",
                    }
                )
            elif not path.exists():
                errors.append(
                    {
                        "source": source_name,
                        "field": field,
                        "path": str(path),
                        "reason": "path does not exist",
                    }
                )
    return errors


def read_table(path: Path, delimiter: str | None = None) -> list[dict[str, str]]:
    if delimiter is None:
        delimiter = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def build_esc50_rows(source_name: str, cfg: dict[str, Any], base_dir: Path) -> list[dict[str, Any]]:
    metadata_csv = require_path(cfg, "metadata_csv", base_dir)
    audio_dir = require_path(cfg, "audio_dir", base_dir)
    dataset = cfg.get("dataset_name", "ESC50")
    rows = []
    for row in read_table(metadata_csv):
        filename = row.get("filename")
        category = row.get("category")
        if not filename or not category:
            raise ValueError("ESC-50 metadata must contain filename and category columns")
        rows.append(
            classification_row(
                row_id=f"{source_name}_{Path(filename).stem}",
                audio_path=audio_dir / filename,
                dataset=dataset,
                expert="event",
                task_type="classification",
                question="What sound event is present in this audio?",
                answer=category,
                source=source_name,
            )
        )
    return existing_audio_rows(rows)


def build_audioset_rows(source_name: str, cfg: dict[str, Any], base_dir: Path) -> list[dict[str, Any]]:
    metadata_csv = require_path(cfg, "metadata_csv", base_dir)
    audio_root = require_path(cfg, "audio_root", base_dir)
    dataset = cfg.get("dataset_name", "AudioSet")
    id_column = str(cfg.get("id_column", "YTID"))
    label_column = str(cfg.get("label_column", "positive_labels"))
    path_column = cfg.get("path_column")
    extension = str(cfg.get("extension", ".wav"))
    ontology = load_audioset_ontology(resolve_data_path(cfg.get("ontology_json"), base_dir))
    rows = []
    for row in read_table(metadata_csv):
        clip_id = row.get(id_column)
        labels_raw = row.get(label_column)
        if not clip_id or not labels_raw:
            continue
        labels = [label.strip().strip('"') for label in labels_raw.split(",") if label.strip()]
        labels = [ontology.get(label, label) for label in labels]
        if not labels:
            continue
        rel_path = row.get(path_column) if path_column else f"{clip_id}{extension}"
        rows.append(
            classification_row(
                row_id=f"{source_name}_{clip_id}",
                audio_path=audio_root / rel_path,
                dataset=dataset,
                expert="event",
                task_type="classification",
                question="What is the primary sound event in this audio?",
                answer=labels[0],
                source=source_name,
                extra={"all_labels": labels},
            )
        )
    return existing_audio_rows(rows)


def load_audioset_ontology(path: Path | None) -> dict[str, str]:
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    mapping = {}
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict) and item.get("id") and item.get("name"):
                mapping[str(item["id"])] = str(item["name"])
    return mapping


def build_voxceleb_rows(source_name: str, cfg: dict[str, Any], base_dir: Path) -> list[dict[str, Any]]:
    root = require_path(cfg, "root", base_dir)
    dataset = cfg.get("dataset_name", "VoxCeleb")
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        speaker = path.relative_to(root).parts[0]
        rows.append(
            classification_row(
                row_id=f"{source_name}_{path.stem}",
                audio_path=path,
                dataset=dataset,
                expert="entity",
                task_type="classification",
                question="Which speaker identity is present in this audio?",
                answer=speaker,
                source=source_name,
            )
        )
    return rows


def build_instrument_rows(source_name: str, cfg: dict[str, Any], base_dir: Path) -> list[dict[str, Any]]:
    metadata_csv = require_path(cfg, "metadata_csv", base_dir)
    audio_root = require_path(cfg, "audio_root", base_dir)
    dataset = cfg.get("dataset_name", "MIR")
    path_column = str(cfg.get("path_column", "audio_path"))
    instrument_column = str(cfg.get("instrument_column", "instrument"))
    id_column = str(cfg.get("id_column", "id"))
    rows = []
    for row in read_table(metadata_csv, cfg.get("delimiter")):
        rel_path = row.get(path_column)
        instrument = row.get(instrument_column)
        if not rel_path or not instrument:
            continue
        rows.append(
            classification_row(
                row_id=f"{source_name}_{row.get(id_column) or Path(rel_path).stem}",
                audio_path=audio_root / rel_path,
                dataset=dataset,
                expert="entity",
                task_type="classification",
                question="Which instrument or sound-producing entity is present?",
                answer=instrument,
                source=source_name,
            )
        )
    return existing_audio_rows(rows)


def build_boundary_rows(source_name: str, cfg: dict[str, Any], base_dir: Path) -> list[dict[str, Any]]:
    metadata = require_path(cfg, "metadata", base_dir)
    audio_root = require_path(cfg, "audio_root", base_dir)
    dataset = cfg.get("dataset_name", "DCASE" if source_name == "dcase" else "VAD")
    delimiter = cfg.get("delimiter")
    filename_column = str(cfg.get("filename_column", "filename"))
    onset_column = str(cfg.get("onset_column", "onset"))
    offset_column = str(cfg.get("offset_column", "offset"))
    label_column = str(cfg.get("label_column", "event_label"))
    structure_options = list(cfg.get("structure_options") or STRUCTURE_OPTIONS)
    question = str(
        cfg.get("question") or "How many active temporal regions are annotated in this audio?"
    )
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_table(metadata, delimiter):
        filename = row.get(filename_column) or row.get("audio_path") or row.get("file")
        if not filename:
            continue
        onset = safe_float(row.get(onset_column) or row.get("start") or row.get("begin"), 0.0)
        offset = safe_float(row.get(offset_column) or row.get("end"), onset)
        grouped[filename].append(
            {
                "onset": onset,
                "offset": max(offset, onset),
                "label": row.get(label_column) or row.get("label") or "active",
            }
        )
    rows = []
    for filename, timestamps in grouped.items():
        count = len(timestamps)
        answer = structure_options[min(count, len(structure_options) - 1)]
        rows.append(
            classification_row(
                row_id=f"{source_name}_{Path(filename).stem}",
                audio_path=audio_root / filename,
                dataset=dataset,
                expert="structure",
                task_type="boundary",
                question=question,
                answer=answer,
                source=source_name,
                extra={"timestamps": timestamps},
                fixed_options=structure_options,
            )
        )
    return existing_audio_rows(rows)


def build_iemocap_rows(source_name: str, cfg: dict[str, Any], base_dir: Path) -> list[dict[str, Any]]:
    metadata_csv = require_path(cfg, "metadata_csv", base_dir)
    audio_root = require_path(cfg, "audio_root", base_dir)
    dataset = cfg.get("dataset_name", "IEMOCAP")
    path_column = str(cfg.get("path_column", "audio_path"))
    emotion_column = str(cfg.get("emotion_column", "emotion"))
    id_column = str(cfg.get("id_column", "id"))
    rows = []
    for row in read_table(metadata_csv, cfg.get("delimiter")):
        rel_path = row.get(path_column)
        emotion = row.get(emotion_column)
        if not rel_path or not emotion:
            continue
        rows.append(
            classification_row(
                row_id=f"{source_name}_{row.get(id_column) or Path(rel_path).stem}",
                audio_path=audio_root / rel_path,
                dataset=dataset,
                expert="modifier",
                task_type="emotion",
                question="What emotion or vocal style is expressed in this audio?",
                answer=emotion,
                source=source_name,
            )
        )
    return existing_audio_rows(rows)


def classification_row(
    row_id: str,
    audio_path: Path,
    dataset: str,
    expert: str,
    task_type: str,
    question: str,
    answer: str,
    source: str,
    extra: dict[str, Any] | None = None,
    fixed_options: list[str] | None = None,
) -> dict[str, Any]:
    row = {
        "id": clean_id(row_id),
        "audio_path": str(audio_path),
        "dataset": dataset,
        "source": source,
        "expert": expert,
        "task_type": task_type,
        "question": question,
        "answer": str(answer),
    }
    if fixed_options:
        row["options"] = fixed_options
        row["answer_letter"] = OPTION_LETTERS[fixed_options.index(str(answer))]
    if extra:
        row.update(extra)
    return row


def clean_id(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"_", "-", "."} else "_" for ch in value)


def existing_audio_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if Path(row["audio_path"]).exists()]


def require_path(cfg: dict[str, Any], key: str, base_dir: Path) -> Path:
    path = resolve_data_path(cfg.get(key), base_dir)
    if path is None:
        raise ValueError(f"Missing required path field {key!r}")
    return path


def apply_max_rows(
    rows: list[dict[str, Any]], cfg: dict[str, Any], rng: random.Random
) -> list[dict[str, Any]]:
    max_rows = cfg.get("max_rows")
    if max_rows is None:
        return rows
    max_rows = int(max_rows)
    if len(rows) <= max_rows:
        return rows
    sampled = rng.sample(rows, max_rows)
    return sorted(sampled, key=lambda row: row["id"])


def add_classification_mcq(rows: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    pools: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        pools[row["expert"]].append(str(row["answer"]))
    pools = {key: sorted(set(values)) for key, values in pools.items()}
    for row in rows:
        if row.get("options") and row.get("answer_letter"):
            continue
        options, letter = make_options(str(row["answer"]), pools[row["expert"]], rng)
        row["options"] = options
        row["answer_letter"] = letter
    return rows


def make_options(
    answer: str, label_pool: list[str], rng: random.Random
) -> tuple[list[str], str]:
    distractors = [label for label in label_pool if label != answer]
    if len(distractors) < 3:
        distractors.extend(
            label
            for label in FALLBACK_DISTRACTORS
            if label != answer and label not in distractors
        )
    selected = rng.sample(distractors, 3) if len(distractors) >= 3 else distractors[:3]
    while len(selected) < 3:
        selected.append(f"other class {len(selected) + 1}")
    options = [answer, *selected[:3]]
    rng.shuffle(options)
    return options, OPTION_LETTERS[options.index(answer)]


def split_rows(
    rows: list[dict[str, Any]], val_fraction: float, rng: random.Random
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = list(rows)
    rng.shuffle(rows)
    if not rows:
        return [], []
    val_count = max(1, int(round(len(rows) * val_fraction))) if len(rows) > 1 else 0
    val_rows = rows[:val_count]
    train_rows = rows[val_count:]
    return sorted(train_rows, key=lambda row: row["id"]), sorted(val_rows, key=lambda row: row["id"])


def build_relation_rows(
    train_event_rows: list[dict[str, Any]],
    val_event_rows: list[dict[str, Any]],
    cfg: dict[str, Any],
    base_dir: Path,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    mixture_dir = resolve_output_path(
        cfg.get("mixture_dir")
        or "data/relation_mixtures",
        base_dir,
    )
    sample_rate = int(cfg.get("sample_rate", 16000))
    gap_seconds = float(cfg.get("gap_seconds", 0.25))
    clip_seconds = float(cfg.get("clip_seconds", 3.0))
    train_pairs = int(cfg.get("train_pairs", 1000))
    val_pairs = int(cfg.get("val_pairs", max(100, train_pairs // 10)))
    train_rows = generate_relation_split(
        train_event_rows,
        train_pairs,
        mixture_dir / "train",
        "train",
        sample_rate,
        gap_seconds,
        clip_seconds,
        rng,
    )
    val_rows = generate_relation_split(
        val_event_rows,
        val_pairs,
        mixture_dir / "val",
        "val",
        sample_rate,
        gap_seconds,
        clip_seconds,
        rng,
    )
    return train_rows, val_rows


def generate_relation_split(
    source_rows: list[dict[str, Any]],
    num_pairs: int,
    mixture_dir: Path,
    split: str,
    sample_rate: int,
    gap_seconds: float,
    clip_seconds: float,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if len(source_rows) < 2 or len({row["answer"] for row in source_rows}) < 2:
        raise ValueError("Relation generation requires at least two distinct event labels")
    mixture_dir.mkdir(parents=True, exist_ok=True)
    label_pool = sorted({str(row["answer"]) for row in source_rows})
    rows = []
    for idx in range(num_pairs):
        for _ in range(100):
            first_source, second_source = rng.sample(source_rows, 2)
            first_label = str(first_source["answer"])
            second_label = str(second_source["answer"])
            if first_label == second_label:
                continue
            if rng.random() < 0.5:
                ordered = [first_source, second_source]
                answer = first_label
            else:
                ordered = [second_source, first_source]
                answer = second_label
            row_id = f"relation_{split}_{idx:08d}"
            output_path = mixture_dir / f"{row_id}.wav"
            if write_sequential_mix(
                ordered[0]["audio_path"],
                ordered[1]["audio_path"],
                output_path,
                sample_rate,
                gap_seconds,
                clip_seconds,
                rng,
            ):
                break
        else:
            raise RuntimeError(f"Could not generate relation mixture {idx} after 100 attempts")
        options, answer_letter = make_options(answer, label_pool, rng)
        rows.append(
            {
                "id": row_id,
                "audio_path": str(output_path),
                "dataset": "SyntheticTemporalRelation",
                "source": "relation",
                "expert": "relation",
                "task_type": "relation",
                "question": "Which event happened first in this audio?",
                "options": options,
                "answer": answer,
                "answer_letter": answer_letter,
                "source_events": [
                    {"audio_path": ordered[0]["audio_path"], "label": str(ordered[0]["answer"])},
                    {"audio_path": ordered[1]["audio_path"], "label": str(ordered[1]["answer"])},
                ],
                "generation_config": {
                    "type": "sequential_concat",
                    "sample_rate": sample_rate,
                    "gap_seconds": gap_seconds,
                    "clip_seconds": clip_seconds,
                },
            }
        )
    return rows


def write_sequential_mix(
    first_path: str,
    second_path: str,
    output_path: Path,
    sample_rate: int,
    gap_seconds: float,
    clip_seconds: float,
    rng: random.Random,
) -> bool:
    try:
        import numpy as np
        import soundfile as sf

        first = load_audio_clip(first_path, sample_rate, clip_seconds, rng)
        second = load_audio_clip(second_path, sample_rate, clip_seconds, rng)
        if first.size == 0 or second.size == 0:
            return False
        gap = np.zeros(int(round(gap_seconds * sample_rate)), dtype=first.dtype)
        audio = np.concatenate([first, gap, second]).astype("float32")
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 0.99:
            audio = audio / peak * 0.99
        sf.write(output_path, audio, sample_rate)
        return True
    except Exception:
        return False


def load_audio_clip(
    path: str,
    sample_rate: int,
    clip_seconds: float,
    rng: random.Random,
) -> Any:
    import math

    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, source_rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if int(source_rate) != int(sample_rate):
        gcd = math.gcd(int(source_rate), int(sample_rate))
        audio = resample_poly(audio, int(sample_rate) // gcd, int(source_rate) // gcd)
        audio = np.asarray(audio, dtype="float32")
    max_samples = int(round(clip_seconds * sample_rate))
    if max_samples <= 0 or audio.shape[0] <= max_samples:
        return audio
    start = rng.randint(0, audio.shape[0] - max_samples)
    return audio[start : start + max_samples]


def build_label_maps(
    train_by_expert: dict[str, list[dict[str, Any]]],
    val_by_expert: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, int]]:
    label_maps: dict[str, dict[str, int]] = {}
    for expert in EXPERTS:
        labels = sorted(
            {
                str(row.get("answer", ""))
                for row in [*train_by_expert.get(expert, []), *val_by_expert.get(expert, [])]
                if row.get("answer") not in (None, "")
            }
        )
        label_maps[expert] = {label: idx for idx, label in enumerate(labels)}
    return label_maps


def assign_numeric_labels(
    rows_by_expert: dict[str, list[dict[str, Any]]], label_maps: dict[str, dict[str, int]]
) -> None:
    for expert, rows in rows_by_expert.items():
        label_map = label_maps[expert]
        for row in rows:
            row["label"] = label_map[str(row["answer"])]


def write_reports(report: dict[str, Any], manifest_dir: Path) -> None:
    manifest_dir.mkdir(parents=True, exist_ok=True)
    with (manifest_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    lines = [
        "# Aspect manifest report",
        "",
        f"- Manifest dir: `{report.get('manifest_dir')}`",
        f"- Run root: `{report.get('run_root')}`",
        "",
        "## Missing Sources",
    ]
    missing = report.get("missing_sources") or []
    if missing:
        for item in missing:
            lines.append(
                f"- {item.get('source')}.{item.get('field')}: "
                f"{item.get('reason')} `{item.get('path')}`"
            )
    else:
        lines.append("- None")
    lines.extend(["", "## Counts"])
    for key, value in (report.get("source_counts") or {}).items():
        lines.append(f"- {key}: {value}")
    for key, value in (report.get("expert_counts") or {}).items():
        lines.append(f"- {key}: train={value['train']}, val={value['val']}")
    lines.extend(["", "## Notes"])
    for note in report.get("notes") or []:
        lines.append(f"- {note}")
    (manifest_dir / "stage1_data_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


if __name__ == "__main__":
    main()
