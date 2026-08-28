"""Check a manifest against the schema the dataset loader requires, and report its composition."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from fame.data.manifest import EXPERTS


LETTERS = {"A", "B", "C", "D"}
SPLIT_NAMES = ("train", "val", "test")
SOURCE_ID_FIELDS = ("source_id", "source_clip_id", "clip_id", "video_id", "YTID", "original_id")
SPEAKER_FIELDS = ("speaker_id", "speaker", "speaker_label")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Stage 1 train/val/test manifests.")
    parser.add_argument("--train", "--train-manifest", dest="train", type=Path, required=True)
    parser.add_argument("--val", "--val-manifest", dest="val", type=Path, required=True)
    parser.add_argument("--test", "--test-manifest", dest="test", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/reports/stage1_manifest_audit"),
    )
    parser.add_argument("--allow_leakage", "--allow-leakage", action="store_true")
    parser.add_argument("--skip_audio_loading", "--skip-audio-loading", action="store_true")
    parser.add_argument("--audio_load_limit", "--audio-load-limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifests = {"train": args.train, "val": args.val}
    if args.test is not None:
        manifests["test"] = args.test
    report = audit_manifests(
        manifests=manifests,
        output_dir=args.output_dir,
        check_audio_loading=not args.skip_audio_loading,
        audio_load_limit=args.audio_load_limit,
    )
    leakage = report.get("leakage", {})
    train_val_leaks = [
        item for item in leakage.get("overlaps", []) if set(item.get("splits", [])) >= {"train", "val"}
    ]
    if train_val_leaks and not args.allow_leakage:
        print(
            f"Detected {len(train_val_leaks)} train/val leakage categories. "
            "Re-run with --allow_leakage only if this is intentional.",
            file=sys.stderr,
        )
        raise SystemExit(2)


def audit_manifests(
    manifests: dict[str, Path],
    output_dir: Path,
    check_audio_loading: bool,
    audio_load_limit: int | None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    invalid_rows: list[dict[str, Any]] = []
    for split, path in manifests.items():
        rows, invalid = load_jsonl_lenient(path, split)
        rows_by_split[split] = rows
        invalid_rows.extend(invalid)

    summary = build_summary(rows_by_split)
    invalid_rows.extend(validate_rows(rows_by_split))
    if check_audio_loading:
        invalid_rows.extend(check_audio_rows(rows_by_split, audio_load_limit))
    overlap_rows, leakage = compute_overlaps(rows_by_split)
    warnings = build_warnings(summary, rows_by_split, leakage)

    report = {
        "manifests": {split: str(path) for split, path in manifests.items()},
        "summary": summary,
        "warnings": warnings,
        "leakage": leakage,
        "num_invalid_rows": len(invalid_rows),
        "num_overlap_rows": len(overlap_rows),
    }
    write_json(report, output_dir / "manifest_audit.json")
    write_jsonl(invalid_rows, output_dir / "invalid_rows.jsonl")
    write_jsonl(overlap_rows, output_dir / "overlap_rows.jsonl")
    write_distribution_csv(summary, output_dir / "distribution_summary.csv")
    write_markdown(report, output_dir / "manifest_audit.md")
    return report


def load_jsonl_lenient(path: Path, split: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    if not path.exists():
        invalid.append({"split": split, "path": str(path), "error": "manifest_file_missing"})
        return rows, invalid
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                invalid.append(
                    {
                        "split": split,
                        "line_no": line_no,
                        "error": "invalid_json",
                        "message": str(exc),
                        "raw_line": stripped,
                    }
                )
                continue
            row["_audit_split"] = split
            row["_audit_line_no"] = line_no
            rows.append(row)
    return rows, invalid


def build_summary(rows_by_split: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for split, rows in rows_by_split.items():
        summary[split] = {
            "total_rows": len(rows),
            "rows_per_expert": counter_dict(row.get("expert") for row in rows),
            "rows_per_dataset": counter_dict(row.get("dataset") for row in rows),
            "rows_per_task_type": counter_dict(row.get("task_type") for row in rows),
            "answer_letter_distribution_per_expert": nested_counter(rows, "expert", "answer_letter"),
            "answer_letter_distribution_per_dataset": nested_counter(rows, "dataset", "answer_letter"),
            "option_count_distribution": counter_dict(len(row.get("options") or []) for row in rows),
            "duplicate_sample_id_count": duplicate_count(row.get("id") or row.get("sample_id") for row in rows),
            "duplicate_audio_path_count": duplicate_count(normalize_path(row.get("audio_path")) for row in rows),
            "nsynth_instrument_family_distribution": counter_dict(
                instrument_family(row) for row in rows if str(row.get("dataset", "")).lower().find("nsynth") >= 0
            ),
            "iemocap_speaker_distribution": counter_dict(
                iemocap_speaker(row) for row in rows if str(row.get("dataset", "")).lower().find("iemocap") >= 0
            ),
            "iemocap_session_distribution": counter_dict(
                iemocap_session(row) for row in rows if str(row.get("dataset", "")).lower().find("iemocap") >= 0
            ),
        }
    return summary


def validate_rows(rows_by_split: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    invalid: list[dict[str, Any]] = []
    for split, rows in rows_by_split.items():
        for row in rows:
            ref = row_ref(row)
            letter = str(row.get("answer_letter", "")).strip().upper()
            if letter not in LETTERS:
                invalid.append({**ref, "error": "invalid_or_missing_answer_letter", "answer_letter": row.get("answer_letter")})
            expert = str(row.get("expert", ""))
            if expert not in EXPERTS:
                invalid.append({**ref, "error": "invalid_expert", "expert": row.get("expert")})
            audio_path = row.get("audio_path")
            if not audio_path or not Path(str(audio_path)).exists():
                invalid.append({**ref, "error": "missing_audio_file", "audio_path": audio_path})
    return invalid


def check_audio_rows(
    rows_by_split: dict[str, list[dict[str, Any]]], audio_load_limit: int | None
) -> list[dict[str, Any]]:
    try:
        import torchaudio
    except Exception as exc:
        return [{"error": "audio_loading_check_unavailable", "message": str(exc)}]
    failures: list[dict[str, Any]] = []
    checked = 0
    for _, rows in rows_by_split.items():
        for row in rows:
            if audio_load_limit is not None and checked >= int(audio_load_limit):
                return failures
            audio_path = row.get("audio_path")
            if not audio_path or not Path(str(audio_path)).exists():
                continue
            checked += 1
            try:
                torchaudio.info(str(audio_path))
            except Exception as exc:
                failures.append(
                    {
                        **row_ref(row),
                        "error": "failed_audio_loading",
                        "audio_path": str(audio_path),
                        "message": str(exc),
                    }
                )
    return failures


def compute_overlaps(rows_by_split: dict[str, list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    overlap_rows: list[dict[str, Any]] = []
    overlaps: list[dict[str, Any]] = []
    overlap_rows.extend(overlap_for_key(rows_by_split, "audio_path", "audio_path", lambda row: normalize_path(row.get("audio_path"))))
    overlap_rows.extend(overlap_for_key(rows_by_split, "source_id", "source_id", source_id))
    overlap_rows.extend(overlap_for_key(rows_by_split, "speaker_id", "speaker_id", speaker_id))
    overlap_rows.extend(esc50_fold_overlap(rows_by_split))
    overlap_rows.extend(relation_source_overlap(rows_by_split))
    grouped: dict[tuple[str, str], set[str]] = defaultdict(set)
    counts: Counter[tuple[str, str]] = Counter()
    for row in overlap_rows:
        key = (row["overlap_type"], str(row["overlap_value"]))
        grouped[key].add(str(row["split"]))
        counts[key] += 1
    for (overlap_type, value), splits in sorted(grouped.items()):
        overlaps.append(
            {
                "overlap_type": overlap_type,
                "overlap_value": value,
                "splits": sorted(splits),
                "rows": counts[(overlap_type, value)],
            }
        )
    return overlap_rows, {"overlaps": overlaps}


def overlap_for_key(
    rows_by_split: dict[str, list[dict[str, Any]]],
    overlap_type: str,
    value_name: str,
    value_fn: Any,
) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rows in rows_by_split.values():
        for row in rows:
            value = value_fn(row)
            if value:
                buckets[str(value)].append(row)
    output: list[dict[str, Any]] = []
    for value, rows in buckets.items():
        splits = {row["_audit_split"] for row in rows}
        if len(splits) <= 1:
            continue
        for row in rows:
            output.append(
                {
                    **row_ref(row),
                    "overlap_type": overlap_type,
                    "overlap_value": value,
                    value_name: value,
                    "splits": sorted(splits),
                }
            )
    return output


def esc50_fold_overlap(rows_by_split: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    fold_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rows in rows_by_split.values():
        for row in rows:
            if str(row.get("dataset", "")).lower() != "esc50":
                continue
            fold = row.get("fold")
            if fold is not None:
                fold_rows[str(fold)].append(row)
    output: list[dict[str, Any]] = []
    for fold, rows in fold_rows.items():
        splits = {row["_audit_split"] for row in rows}
        if len(splits) <= 1:
            continue
        for row in rows:
            output.append({**row_ref(row), "overlap_type": "esc50_fold", "overlap_value": fold, "splits": sorted(splits)})
    return output


def relation_source_overlap(rows_by_split: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rows in rows_by_split.values():
        for row in rows:
            if row.get("expert") != "relation":
                continue
            for source in row.get("source_events") or row.get("sources") or []:
                if isinstance(source, dict):
                    value = source.get("source_id") or source.get("audio_path") or source.get("id")
                else:
                    value = source
                if value:
                    buckets[normalize_path(value)].append(row)
    output: list[dict[str, Any]] = []
    for value, rows in buckets.items():
        splits = {row["_audit_split"] for row in rows}
        if len(splits) <= 1:
            continue
        for row in rows:
            output.append(
                {
                    **row_ref(row),
                    "overlap_type": "relation_source_event",
                    "overlap_value": value,
                    "splits": sorted(splits),
                }
            )
    return output


def build_warnings(summary: dict[str, Any], rows_by_split: dict[str, list[dict[str, Any]]], leakage: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    for split, split_summary in summary.items():
        for expert in EXPERTS:
            count = int(split_summary["rows_per_expert"].get(expert, 0))
            if count < (200 if split != "train" else 1000):
                warnings.append(f"{split}: expert {expert} has low sample count ({count})")
        for dataset, count in split_summary["rows_per_dataset"].items():
            if int(count) < 20:
                warnings.append(f"{split}: dataset {dataset} has very low sample count ({count})")
        for group_name in ("answer_letter_distribution_per_expert", "answer_letter_distribution_per_dataset"):
            for group, dist in split_summary[group_name].items():
                total = sum(int(v) for v in dist.values())
                if total < 20:
                    continue
                expected = total / 4.0
                for letter in sorted(LETTERS):
                    value = int(dist.get(letter, 0))
                    if value < 0.5 * expected or value > 1.5 * expected:
                        warnings.append(f"{split}: answer-letter imbalance in {group_name}/{group}: {dist}")
                        break
    if leakage.get("overlaps"):
        warnings.append(f"Detected {len(leakage['overlaps'])} cross-split overlap categories")
    return warnings


def write_distribution_csv(summary: dict[str, Any], path: Path) -> None:
    rows: list[dict[str, Any]] = []
    for split, split_summary in summary.items():
        for key, value in split_summary.items():
            if isinstance(value, dict) and all(not isinstance(v, dict) for v in value.values()):
                for name, count in value.items():
                    rows.append({"split": split, "group": key, "name": name, "count": count})
            elif isinstance(value, dict):
                for parent, dist in value.items():
                    for name, count in dist.items():
                        rows.append({"split": split, "group": key, "name": f"{parent}/{name}", "count": count})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", "group", "name", "count"])
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = ["# Stage 1 Manifest Audit", ""]
    for split, split_summary in report["summary"].items():
        lines.extend(
            [
                f"## {split}",
                "",
                f"- total rows: {split_summary['total_rows']}",
                f"- rows per expert: `{json.dumps(split_summary['rows_per_expert'], sort_keys=True)}`",
                f"- rows per dataset: `{json.dumps(split_summary['rows_per_dataset'], sort_keys=True)}`",
                f"- rows per task_type: `{json.dumps(split_summary['rows_per_task_type'], sort_keys=True)}`",
                f"- option counts: `{json.dumps(split_summary['option_count_distribution'], sort_keys=True)}`",
                f"- duplicate sample IDs: {split_summary['duplicate_sample_id_count']}",
                f"- duplicate audio paths: {split_summary['duplicate_audio_path_count']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Leakage",
            "",
            f"- overlap categories: {len(report['leakage'].get('overlaps', []))}",
            "",
            "| Type | Value | Splits | Rows |",
            "|---|---|---|---:|",
        ]
    )
    for item in report["leakage"].get("overlaps", [])[:100]:
        lines.append(
            f"| {item['overlap_type']} | `{item['overlap_value']}` | {','.join(item['splits'])} | {item['rows']} |"
        )
    lines.extend(["", "## Warnings", ""])
    for warning in report.get("warnings", []):
        lines.append(f"- {warning}")
    lines.extend(
        [
            "",
            "## Files",
            "",
            "- `manifest_audit.json`: complete machine-readable audit",
            "- `invalid_rows.jsonl`: invalid/missing fields and audio-load failures",
            "- `overlap_rows.jsonl`: rows involved in cross-split overlaps",
            "- `distribution_summary.csv`: flat distributions for plotting",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def nested_counter(rows: list[dict[str, Any]], outer_key: str, inner_key: str) -> dict[str, dict[str, int]]:
    output: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        outer = str(row.get(outer_key) or "missing")
        inner = str(row.get(inner_key) or "missing").strip().upper()
        output[outer][inner] += 1
    return {key: dict(counter) for key, counter in sorted(output.items())}


def counter_dict(values: Any) -> dict[str, int]:
    return dict(sorted(Counter(str(value) if value not in (None, "") else "missing" for value in values).items()))


def duplicate_count(values: Any) -> int:
    counts = Counter(str(value) for value in values if value not in (None, ""))
    return sum(count - 1 for count in counts.values() if count > 1)


def source_id(row: dict[str, Any]) -> str | None:
    for field in SOURCE_ID_FIELDS:
        if row.get(field):
            return str(row[field])
    metadata = row.get("source_metadata")
    if isinstance(metadata, dict):
        for field in SOURCE_ID_FIELDS:
            if metadata.get(field):
                return str(metadata[field])
    return None


def speaker_id(row: dict[str, Any]) -> str | None:
    for field in SPEAKER_FIELDS:
        if row.get(field):
            return str(row[field])
    row_id = str(row.get("id") or "")
    match = re.search(r"(Ses\d{2}[FM])", row_id)
    if match:
        return match.group(1)
    audio_path = str(row.get("audio_path") or "")
    parts = Path(audio_path).parts
    for part in parts:
        if re.match(r"id\d+", part):
            return part
    return None


def iemocap_speaker(row: dict[str, Any]) -> str:
    return speaker_id(row) or "missing"


def iemocap_session(row: dict[str, Any]) -> str:
    text = str(row.get("session") or row.get("id") or row.get("audio_path") or "")
    match = re.search(r"Ses(\d{2})", text)
    return f"Ses{match.group(1)}" if match else "missing"


def instrument_family(row: dict[str, Any]) -> str:
    if row.get("instrument_family"):
        return str(row["instrument_family"])
    if row.get("instrument"):
        return str(row["instrument"])
    if row.get("answer"):
        return str(row["answer"])
    return "missing"


def normalize_path(value: Any) -> str:
    if value in (None, ""):
        return ""
    return str(Path(str(value)).expanduser())


def row_ref(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "split": row.get("_audit_split"),
        "line_no": row.get("_audit_line_no"),
        "id": row.get("id") or row.get("sample_id"),
        "audio_path": row.get("audio_path"),
        "dataset": row.get("dataset"),
        "expert": row.get("expert"),
        "task_type": row.get("task_type"),
    }


def write_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
