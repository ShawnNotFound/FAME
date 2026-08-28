"""Assemble the per-source aspect manifests into one Stage 1 train/val split.

Takes the event/entity slices produced by `build_aspect_manifests.py` together with the
separately built structure and relation slices, resolves the ESC-50 fold split so no clip
crosses train and val, and writes the combined manifests plus a report of the per-aspect counts.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combine repaired Stage 1 v2 manifests.")
    parser.add_argument("--stage1-train", type=Path, default=Path("data/aspect/stage1_train_manifest.jsonl"))
    parser.add_argument("--stage1-val", type=Path, default=Path("data/aspect/stage1_val_manifest.jsonl"))
    parser.add_argument("--structure-train", type=Path, default=Path("data/aspect/structure_v2_train.jsonl"))
    parser.add_argument("--structure-val", type=Path, default=Path("data/aspect/structure_v2_val.jsonl"))
    parser.add_argument("--structure-test", type=Path, default=Path("data/aspect/structure_v2_test.jsonl"))
    parser.add_argument("--relation-train", type=Path, default=Path("data/aspect/relation_v2_train.jsonl"))
    parser.add_argument("--relation-val", type=Path, default=Path("data/aspect/relation_v2_val.jsonl"))
    parser.add_argument("--relation-test", type=Path, default=Path("data/aspect/relation_v2_test.jsonl"))
    parser.add_argument(
        "--esc50-metadata-csv",
        type=Path,
        default=Path("data/raw/esc50/metadata.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/aspect"))
    parser.add_argument(
        "--output-prefix",
        default="aspect",
        help="stem for the combined manifests",
    )
    parser.add_argument("--report", type=Path, default=Path("data/reports/stage1_v2_manifest_report.md"))
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--event-test-min", type=int, default=200)
    parser.add_argument("--entity-test-min", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    original = load_jsonl(args.stage1_train) + load_jsonl(args.stage1_val)
    event_splits, event_report = split_event_rows(
        [row for row in original if row.get("expert") == "event"],
        args.esc50_metadata_csv,
        rng,
    )
    entity_splits, entity_report = split_entity_rows(
        [row for row in original if row.get("expert") == "entity"],
        rng,
    )
    modifier_rows = [row for row in original if row.get("expert") == "modifier"]
    modifier_splits = split_modifier_by_speaker(modifier_rows, rng)
    train_rows = (
        event_splits["train"]
        + entity_splits["train"]
        + modifier_splits["train"]
        + load_jsonl(args.structure_train)
        + load_jsonl(args.relation_train)
    )
    val_rows = (
        event_splits["val"]
        + entity_splits["val"]
        + modifier_splits["val"]
        + load_jsonl(args.structure_val)
        + load_jsonl(args.relation_val)
    )
    test_rows = (
        event_splits["test"]
        + entity_splits["test"]
        + modifier_splits["test"]
        + load_jsonl(args.structure_test)
        + load_jsonl(args.relation_test)
    )
    repair_status = {
        "event": event_report,
        "entity": entity_report,
        "target_minimums": {
            "event_test_min": args.event_test_min,
            "entity_test_min": args.entity_test_min,
        },
    }
    outputs = {
        "train": args.output_dir / f"{args.output_prefix}_train_manifest.jsonl",
        "val": args.output_dir / f"{args.output_prefix}_val_manifest.jsonl",
        "test": args.output_dir / f"{args.output_prefix}_test_manifest.jsonl",
    }
    write_jsonl(train_rows, outputs["train"])
    write_jsonl(val_rows, outputs["val"])
    write_jsonl(test_rows, outputs["test"])
    write_report({"train": train_rows, "val": val_rows, "test": test_rows}, outputs, args.report, repair_status)
    if len(event_splits["test"]) < args.event_test_min or len(entity_splits["test"]) < args.entity_test_min:
        print(json.dumps(repair_status, indent=2, sort_keys=True))
        raise SystemExit(2)


def split_event_rows(
    rows: list[dict[str, Any]],
    esc50_metadata_csv: Path,
    rng: random.Random,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    esc50_metadata = load_esc50_metadata(esc50_metadata_csv)
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[str(row.get("dataset") or "unknown")].append(enrich_event_row(row, esc50_metadata))

    splits = {"train": [], "val": [], "test": []}
    report: dict[str, Any] = {
        "input_rows": len(rows),
        "datasets": {},
        "missing_or_insufficient": [],
        "split_policy": {
            "ESC50": "folds 1/2/3 train, fold 4 val, fold 5 test",
            "AudioSet": "stable source_id split, 80/10/10 train/val/test",
        },
    }
    for dataset, dataset_rows in sorted(by_dataset.items()):
        if dataset == "ESC50":
            dataset_splits = split_esc50_by_fold(dataset_rows)
        else:
            dataset_splits = stable_group_split(dataset_rows, source_id, rng, train_fraction=0.8, val_fraction=0.1)
        for split in splits:
            splits[split].extend(dataset_splits[split])
        report["datasets"][dataset] = {
            split: len(dataset_splits[split]) for split in ("train", "val", "test")
        }
    if not splits["test"]:
        report["missing_or_insufficient"].append(
            "No event test rows could be created. Need ESC-50 fold metadata or enough AudioSet source IDs for a held-out split."
        )
    return sort_splits(splits), report


def split_entity_rows(
    rows: list[dict[str, Any]],
    rng: random.Random,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[str(row.get("dataset") or "unknown")].append(enrich_entity_row(row))

    splits = {"train": [], "val": [], "test": []}
    report: dict[str, Any] = {
        "input_rows": len(rows),
        "datasets": {},
        "missing_or_insufficient": [],
        "split_policy": {
            "MiniVoxCeleb1": "speaker-disjoint train/val/test split",
            "NSynthInstrument": "source note/instrument group split, 70/10/20 train/val/test",
        },
    }
    for dataset, dataset_rows in sorted(by_dataset.items()):
        if dataset == "MiniVoxCeleb1":
            dataset_splits = split_voxceleb_by_speaker(dataset_rows, rng)
        elif dataset == "NSynthInstrument":
            dataset_splits = stable_group_split(
                dataset_rows, source_id, rng, train_fraction=0.7, val_fraction=0.1
            )
        else:
            dataset_splits = stable_group_split(dataset_rows, source_id, rng, train_fraction=0.75, val_fraction=0.1)
        for split in splits:
            splits[split].extend(dataset_splits[split])
        report["datasets"][dataset] = {
            split: len(dataset_splits[split]) for split in ("train", "val", "test")
        }
    if not splits["test"]:
        report["missing_or_insufficient"].append(
            "No entity test rows could be created. Need VoxCeleb speaker IDs or NSynth source metadata for a held-out split."
        )
    return sort_splits(splits), report


def enrich_event_row(row: dict[str, Any], esc50_metadata: dict[str, dict[str, str]]) -> dict[str, Any]:
    updated = dict(row)
    dataset = str(updated.get("dataset") or "")
    audio_stem = Path(str(updated.get("audio_path") or updated.get("id") or "")).stem
    if dataset == "ESC50":
        metadata = esc50_metadata.get(audio_stem) or esc50_metadata.get(strip_prefix(str(updated.get("id")), "esc50_")) or {}
        fold = str(metadata.get("fold") or esc50_fold_from_stem(audio_stem) or "")
        source_clip = esc50_source_clip_id(audio_stem)
        updated["fold"] = int(fold) if fold.isdigit() else fold
        updated["source_id"] = f"esc50:{source_clip}"
        updated["source_clip_id"] = f"esc50:{source_clip}"
        updated.setdefault("category", metadata.get("category") or updated.get("answer"))
    elif dataset == "AudioSet":
        clip_id = strip_prefix(str(updated.get("id") or audio_stem), "audioset_")
        updated["source_id"] = f"audioset:{clip_id}"
        updated["video_id"] = clip_id
    else:
        updated["source_id"] = f"{dataset}:{audio_stem}"
    return updated


def enrich_entity_row(row: dict[str, Any]) -> dict[str, Any]:
    updated = dict(row)
    dataset = str(updated.get("dataset") or "")
    audio_path = Path(str(updated.get("audio_path") or ""))
    audio_stem = audio_path.stem or str(updated.get("id") or "")
    if dataset == "MiniVoxCeleb1":
        speaker = voxceleb_speaker_from_path(audio_path)
        updated["speaker_id"] = speaker
        updated["source_id"] = f"voxceleb:{audio_stem}"
        updated["source_clip_id"] = f"voxceleb:{audio_stem}"
    elif dataset == "NSynthInstrument":
        source, family = nsynth_source_and_family(str(updated.get("id") or audio_stem))
        updated["source_id"] = f"nsynth:{source}"
        updated["source_clip_id"] = f"nsynth:{source}"
        updated["instrument_family"] = family
    else:
        updated["source_id"] = f"{dataset}:{audio_stem}"
    return updated


def load_esc50_metadata(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    output: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            filename = row.get("filename")
            if filename:
                output[Path(filename).stem] = dict(row)
    return output


def split_esc50_by_fold(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    splits = {"train": [], "val": [], "test": []}
    fallback_rows: list[dict[str, Any]] = []
    for row in rows:
        fold = str(row.get("fold") or "")
        if fold in {"1", "2", "3"}:
            splits["train"].append(row)
        elif fold == "4":
            splits["val"].append(row)
        elif fold == "5":
            splits["test"].append(row)
        else:
            fallback_rows.append(row)
    if fallback_rows:
        fallback_splits = stable_group_split(fallback_rows, source_id, random.Random(1234), train_fraction=0.8, val_fraction=0.1)
        for split in splits:
            splits[split].extend(fallback_splits[split])
    return sort_splits(splits)


def split_voxceleb_by_speaker(rows: list[dict[str, Any]], rng: random.Random) -> dict[str, list[dict[str, Any]]]:
    speakers = sorted({str(row.get("speaker_id") or "unknown") for row in rows})
    rng.shuffle(speakers)
    splits = {"train": [], "val": [], "test": []}
    if len(speakers) >= 3:
        test_speakers = {speakers[-1]}
        val_speakers = {speakers[-2]}
        train_speakers = set(speakers[:-2])
    elif len(speakers) == 2:
        test_speakers = {speakers[-1]}
        val_speakers = set()
        train_speakers = {speakers[0]}
    else:
        test_speakers = set()
        val_speakers = set()
        train_speakers = set(speakers)
    for row in rows:
        speaker = str(row.get("speaker_id") or "unknown")
        if speaker in test_speakers:
            splits["test"].append(row)
        elif speaker in val_speakers:
            splits["val"].append(row)
        elif speaker in train_speakers:
            splits["train"].append(row)
    return sort_splits(splits)


def stable_group_split(
    rows: list[dict[str, Any]],
    group_fn: Any,
    rng: random.Random,
    train_fraction: float,
    val_fraction: float,
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(group_fn(row) or row.get("id") or row.get("audio_path"))].append(row)
    groups = sorted(grouped)
    rng.shuffle(groups)
    if len(groups) <= 1:
        return {"train": list(rows), "val": [], "test": []}
    train_count = max(1, int(round(len(groups) * train_fraction)))
    val_count = max(1, int(round(len(groups) * val_fraction))) if len(groups) >= 3 else 0
    if train_count + val_count >= len(groups):
        train_count = max(1, len(groups) - 2)
        val_count = 1 if len(groups) >= 3 else 0
    train_groups = set(groups[:train_count])
    val_groups = set(groups[train_count : train_count + val_count])
    test_groups = set(groups[train_count + val_count :])
    splits = {"train": [], "val": [], "test": []}
    for group, group_rows in grouped.items():
        if group in test_groups:
            splits["test"].extend(group_rows)
        elif group in val_groups:
            splits["val"].extend(group_rows)
        elif group in train_groups:
            splits["train"].extend(group_rows)
    return sort_splits(splits)


def sort_splits(splits: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    return {split: sorted(rows, key=lambda row: str(row.get("id") or row.get("audio_path"))) for split, rows in splits.items()}


def source_id(row: dict[str, Any]) -> str:
    value = row.get("source_id") or row.get("source_clip_id") or row.get("clip_id") or row.get("video_id")
    if value:
        return str(value)
    return str(row.get("id") or row.get("audio_path") or "")


def strip_prefix(value: str, prefix: str) -> str:
    return value[len(prefix) :] if value.startswith(prefix) else value


def esc50_fold_from_stem(stem: str) -> str | None:
    match = re.match(r"([1-5])-", stem)
    return match.group(1) if match else None


def esc50_source_clip_id(stem: str) -> str:
    parts = stem.split("-")
    if len(parts) >= 4:
        return "-".join([parts[0], parts[1], parts[-1]])
    return stem


def voxceleb_speaker_from_path(path: Path) -> str:
    parts = path.parts
    if len(parts) >= 2:
        return parts[-2]
    return "unknown"


def nsynth_source_and_family(identifier: str) -> tuple[str, str]:
    value = strip_prefix(identifier, "mir_")
    match = re.match(r"(?:train|valid|test)_([^_]+)_([^_]+)_([^-]+)-", value)
    if match:
        instrument, family, source_no = match.groups()
        return f"{instrument}_{family}_{source_no}", family
    parts = value.split("_")
    family = parts[2] if len(parts) >= 3 else "unknown"
    return value.rsplit("-", 2)[0], family


def split_modifier_by_speaker(rows: list[dict[str, Any]], rng: random.Random) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[speaker_id(row)].append(row)
    speakers = sorted(grouped)
    rng.shuffle(speakers)
    if len(speakers) >= 3:
        test_speakers = set(speakers[-1:])
        val_speakers = set(speakers[-2:-1])
        train_speakers = set(speakers[:-2])
    else:
        val_speakers = set(speakers[-1:])
        test_speakers = set()
        train_speakers = set(speakers[:-1])
    splits = {"train": [], "val": [], "test": []}
    for speaker, speaker_rows in grouped.items():
        fixed_rows = [with_speaker(row, speaker) for row in speaker_rows]
        if speaker in test_speakers:
            splits["test"].extend(fixed_rows)
        elif speaker in val_speakers:
            splits["val"].extend(fixed_rows)
        else:
            splits["train"].extend(fixed_rows)
    return splits


def speaker_id(row: dict[str, Any]) -> str:
    if row.get("speaker_id"):
        return str(row["speaker_id"])
    text = str(row.get("id") or row.get("audio_path") or "")
    match = re.search(r"(Ses\d{2}[FM])", text)
    return match.group(1) if match else "unknown"


def with_speaker(row: dict[str, Any], speaker: str) -> dict[str, Any]:
    updated = dict(row)
    updated["speaker_id"] = speaker
    updated["session"] = speaker[:5] if speaker.startswith("Ses") else "unknown"
    return updated


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_report(
    rows_by_split: dict[str, list[dict[str, Any]]],
    outputs: dict[str, Path],
    path: Path,
    repair_status: dict[str, Any],
) -> None:
    lines = ["# Stage 1 V2 Manifest Report", ""]
    for split, rows in rows_by_split.items():
        experts = Counter(row.get("expert") for row in rows)
        datasets = Counter(row.get("dataset") for row in rows)
        speakers = sorted({row.get("speaker_id") for row in rows if row.get("expert") == "modifier"})
        letters = Counter(row.get("answer_letter") for row in rows)
        lines.extend(
            [
                f"## {split}",
                "",
                f"- output: `{outputs[split]}`",
                f"- rows: {len(rows)}",
                f"- experts: `{dict(experts)}`",
                f"- datasets: `{dict(datasets)}`",
                f"- answer letters: `{dict(letters)}`",
                f"- modifier speakers: `{speakers}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Repairs",
            "",
            "- Replaced original low-count structure rows with `structure_v2_*` manifests.",
            "- Replaced original relation rows with `relation_v2_*` manifests.",
            "- Re-split IEMOCAP modifier data by speaker to avoid train/val speaker leakage.",
            "- Re-split event data to create held-out ESC-50/AudioSet test rows.",
            "- Re-split entity data to create held-out VoxCeleb/NSynth test rows.",
        ]
    )
    lines.extend(["", "## Event/Entity Test Repair", ""])
    for expert in ("event", "entity"):
        status = repair_status.get(expert) or {}
        lines.extend([f"### {expert}", "", f"- input rows: {status.get('input_rows')}", ""])
        lines.extend(["| Dataset | Train | Val | Test |", "|---|---:|---:|---:|"])
        for dataset, counts in sorted((status.get("datasets") or {}).items()):
            lines.append(
                f"| {dataset} | {counts.get('train', 0)} | {counts.get('val', 0)} | {counts.get('test', 0)} |"
            )
        policies = status.get("split_policy") or {}
        if policies:
            lines.extend(["", "Split policy:"])
            lines.extend([f"- {name}: {policy}" for name, policy in sorted(policies.items())])
        missing = status.get("missing_or_insufficient") or []
        if missing:
            lines.extend(["", "Missing/insufficient data:"])
            lines.extend([f"- {item}" for item in missing])
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
