"""Build the structure-aspect manifest slice.

The structure expert is supervised by counting annotated regions -- speech regions in
OrationVAD, sound-event classes in DCASE 2016 Task 2 -- so this turns each annotation file into
multiple-choice rows over those counts.

Provenance note. The DCASE source used here is a third-party repackaging labelled "test" whose
onset and offset annotations are flattened to the whole clip, which makes the timing questions
answerable by choosing the widest option, and its distractors are sampled with replacement from
a small pool so some rows repeat. It is nevertheless what the reported structure expert was
trained on. Using the official development release instead changes this slice, and therefore the
results.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


LETTERS = "ABCD"


@dataclass
class Clip:
    source_id: str
    dataset: str
    audio_path: Path
    segments: list[dict[str, Any]]
    duration: float
    sample_rate: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build expanded Stage 1 structure v2 manifests.")
    parser.add_argument("--inventory", type=Path, default=Path("configs/real_stage1/dataset_inventory.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/aspect"))
    parser.add_argument("--report", type=Path, default=Path("data/reports/structure_v2_report.md"))
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--train-target", type=int, default=1000)
    parser.add_argument("--val-target", type=int, default=200)
    parser.add_argument("--test-target", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    inventory = load_yaml(args.inventory)
    clips = load_structure_clips(inventory)
    if not clips:
        raise RuntimeError("No DCASE/VAD clips found for structure v2 generation")
    split_clips = split_by_source(clips, rng)
    targets = {"train": args.train_target, "val": args.val_target, "test": args.test_target}
    output_paths: dict[str, Path] = {}
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    for split, split_items in split_clips.items():
        rows = generate_rows_for_split(split, split_items, targets[split], rng)
        rows_by_split[split] = rows
        output_path = args.output_dir / f"structure_v2_{split}.jsonl"
        write_jsonl(rows, output_path)
        output_paths[split] = output_path
    write_report(rows_by_split, split_clips, output_paths, args.report)


def load_structure_clips(inventory: dict[str, Any]) -> list[Clip]:
    sources = inventory.get("sources") or {}
    clips: list[Clip] = []
    if (sources.get("vad") or {}).get("enabled", False):
        clips.extend(load_segment_clips(sources["vad"], default_dataset="OrationVAD", speech_labels={"speech"}))
    if (sources.get("dcase") or {}).get("enabled", False):
        clips.extend(load_segment_clips(sources["dcase"], default_dataset="DCASE2016Task2", speech_labels={"speech"}))
    return clips


def load_segment_clips(cfg: dict[str, Any], default_dataset: str, speech_labels: set[str]) -> list[Clip]:
    metadata = Path(str(cfg["metadata"]))
    audio_root = Path(str(cfg["audio_root"]))
    delimiter = str(cfg.get("delimiter") or "\t")
    filename_column = str(cfg.get("filename_column", "filename"))
    onset_column = str(cfg.get("onset_column", "onset"))
    offset_column = str(cfg.get("offset_column", "offset"))
    label_column = str(cfg.get("label_column", "label"))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with metadata.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        for row in reader:
            filename = row.get(filename_column) or row.get("audio_path") or row.get("file")
            if not filename:
                continue
            label = str(row.get(label_column, "")).strip()
            onset = safe_float(row.get(onset_column), 0.0)
            offset = safe_float(row.get(offset_column), onset)
            grouped[filename].append(
                {
                    "onset": max(0.0, onset),
                    "offset": max(onset, offset),
                    "label": label,
                    "is_speech": label.lower() in speech_labels,
                }
            )
    clips: list[Clip] = []
    for filename, segments in grouped.items():
        audio_path = audio_root / filename
        if not audio_path.exists():
            continue
        sample_rate, duration = audio_info(audio_path)
        if duration <= 0:
            duration = max((float(seg["offset"]) for seg in segments), default=0.0)
        source_id = f"{default_dataset}:{Path(filename).stem}"
        clips.append(
            Clip(
                source_id=source_id,
                dataset=str(cfg.get("dataset_name") or default_dataset),
                audio_path=audio_path,
                segments=segments,
                duration=duration,
                sample_rate=sample_rate,
            )
        )
    return clips


def split_by_source(clips: list[Clip], rng: random.Random) -> dict[str, list[Clip]]:
    shuffled = clips[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    train_end = max(1, int(round(n * 0.7)))
    val_end = max(train_end + 1, int(round(n * 0.85))) if n >= 3 else train_end
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def generate_rows_for_split(split: str, clips: list[Clip], target: int, rng: random.Random) -> list[dict[str, Any]]:
    if not clips:
        return []
    builders = [
        build_speech_presence,
        build_vad_range,
        build_boundary_start,
        build_onset_offset,
        build_temporal_structure,
        build_speech_noise_order,
        build_longest_silence,
        build_event_ordering,
    ]
    rows: list[dict[str, Any]] = []
    attempts = 0
    while len(rows) < target and attempts < target * 20:
        attempts += 1
        clip = clips[(attempts - 1) % len(clips)]
        builder = builders[(attempts - 1) % len(builders)]
        row = builder(clip, split, len(rows), rng)
        if row is None:
            continue
        rows.append(row)
    return rows


def build_speech_presence(clip: Clip, split: str, index: int, rng: random.Random) -> dict[str, Any] | None:
    speech = speech_segments(clip)
    if not speech:
        return None
    answer_segment = rng.choice(speech)
    ranges = time_range_options(clip.duration, answer_segment, rng)
    return mcq_row(
        clip,
        split,
        index,
        "speech_presence",
        "Which segment contains speech?",
        ranges["options"],
        ranges["answer"],
        timestamps=speech,
    )


def build_vad_range(clip: Clip, split: str, index: int, rng: random.Random) -> dict[str, Any] | None:
    speech = speech_segments(clip)
    if not speech:
        return None
    answer_segment = max(speech, key=lambda seg: float(seg["offset"]) - float(seg["onset"]))
    ranges = time_range_options(clip.duration, answer_segment, rng)
    return mcq_row(
        clip,
        split,
        index,
        "vad_range",
        "During which time range is speech most likely present?",
        ranges["options"],
        ranges["answer"],
        timestamps=speech,
    )


def build_boundary_start(clip: Clip, split: str, index: int, rng: random.Random) -> dict[str, Any] | None:
    event = first_active_segment(clip)
    if event is None:
        return None
    answer = quantized_time(float(event["onset"]))
    distractors = time_point_distractors(clip.duration, float(event["onset"]), rng)
    return mcq_row(
        clip,
        split,
        index,
        "boundary_start",
        "When does the main sound event start?",
        distractors + [answer],
        answer,
        timestamps=[event],
    )


def build_onset_offset(clip: Clip, split: str, index: int, rng: random.Random) -> dict[str, Any] | None:
    event = longest_active_segment(clip)
    if event is None:
        return None
    answer = format_range(float(event["onset"]), float(event["offset"]))
    options = range_distractors(clip.duration, float(event["onset"]), float(event["offset"]), rng) + [answer]
    return mcq_row(
        clip,
        split,
        index,
        "onset_offset",
        "Which option best describes the start and end of the main event?",
        options,
        answer,
        timestamps=[event],
    )


def build_temporal_structure(clip: Clip, split: str, index: int, rng: random.Random) -> dict[str, Any] | None:
    active = active_segments(clip)
    if not active:
        return None
    answer = structure_description(active)
    options = [
        "one continuous active region",
        "several separated active regions",
        "active sound mainly at the beginning",
        "active sound mainly near the end",
    ]
    if answer not in options:
        options[0] = answer
    return mcq_row(
        clip,
        split,
        index,
        "temporal_structure",
        "Which option best describes the audio structure?",
        options,
        answer,
        timestamps=active,
    )


def build_speech_noise_order(clip: Clip, split: str, index: int, rng: random.Random) -> dict[str, Any] | None:
    speech = speech_segments(clip)
    nonspeech = [seg for seg in clip.segments if not seg.get("is_speech")]
    if not speech or not nonspeech:
        return None
    answer = "speech occurs before the background noise" if speech[0]["onset"] < nonspeech[0]["onset"] else "speech occurs after the background noise"
    options = [
        "speech occurs before the background noise",
        "speech occurs after the background noise",
        "speech and background noise start at the same time",
        "there is no speech in the audio",
    ]
    return mcq_row(
        clip,
        split,
        index,
        "speech_noise_order",
        "Does speech occur before or after the background noise?",
        options,
        answer,
        timestamps=speech + nonspeech[:2],
    )


def build_longest_silence(clip: Clip, split: str, index: int, rng: random.Random) -> dict[str, Any] | None:
    silences = silence_segments(clip)
    if not silences:
        return None
    silence = max(silences, key=lambda seg: seg["offset"] - seg["onset"])
    ranges = time_range_options(clip.duration, silence, rng)
    return mcq_row(
        clip,
        split,
        index,
        "longest_silence",
        "Where is the longest silence?",
        ranges["options"],
        ranges["answer"],
        timestamps=silences,
    )


def build_event_ordering(clip: Clip, split: str, index: int, rng: random.Random) -> dict[str, Any] | None:
    labels = [seg for seg in active_segments(clip) if str(seg.get("label", "0")) not in {"", "0"}]
    ordered = sorted(labels, key=lambda seg: (float(seg["onset"]), float(seg["offset"])))
    unique = []
    for seg in ordered:
        if str(seg["label"]) not in [str(item["label"]) for item in unique]:
            unique.append(seg)
    if len(unique) < 2:
        return None
    answer = str(unique[0]["label"])
    distractors = [str(seg["label"]) for seg in unique[1:4]]
    while len(distractors) < 3:
        distractors.append(f"event option {len(distractors) + 1}")
    return mcq_row(
        clip,
        split,
        index,
        "event_ordering",
        "Which sound occurs first?",
        distractors[:3] + [answer],
        answer,
        timestamps=unique[:4],
    )


def mcq_row(
    clip: Clip,
    split: str,
    index: int,
    template_type: str,
    question: str,
    raw_options: list[str],
    answer: str,
    timestamps: list[dict[str, Any]],
) -> dict[str, Any]:
    options = dedupe_options(raw_options, answer)
    answer_slot = index % 4
    options = [option for option in options if option != answer]
    options = options[:3]
    while len(options) < 3:
        options.append(f"none of the listed intervals {len(options) + 1}")
    options.insert(answer_slot, answer)
    return {
        "id": f"structure_v2_{split}_{template_type}_{safe_id(clip.source_id)}_{index:06d}",
        "sample_id": f"structure_v2_{split}_{index:06d}",
        "source_id": clip.source_id,
        "dataset": clip.dataset,
        "expert": "structure",
        "task_type": "boundary",
        "template_type": template_type,
        "question": question,
        "options": options[:4],
        "answer": answer,
        "answer_letter": LETTERS[answer_slot],
        "audio_path": str(clip.audio_path),
        "duration": clip.duration,
        "sample_rate": clip.sample_rate,
        "timestamps": clean_timestamps(timestamps),
        "source_metadata": {
            "source_id": clip.source_id,
            "dataset": clip.dataset,
            "num_segments": len(clip.segments),
        },
        "label": answer_slot,
    }


def speech_segments(clip: Clip) -> list[dict[str, Any]]:
    return sorted([seg for seg in clip.segments if seg.get("is_speech")], key=lambda seg: seg["onset"])


def active_segments(clip: Clip) -> list[dict[str, Any]]:
    return sorted(
        [seg for seg in clip.segments if str(seg.get("label", "")).strip() not in {"", "0", "none", "silence"}],
        key=lambda seg: seg["onset"],
    )


def first_active_segment(clip: Clip) -> dict[str, Any] | None:
    active = active_segments(clip)
    return active[0] if active else None


def longest_active_segment(clip: Clip) -> dict[str, Any] | None:
    active = active_segments(clip)
    return max(active, key=lambda seg: float(seg["offset"]) - float(seg["onset"])) if active else None


def silence_segments(clip: Clip) -> list[dict[str, float]]:
    active = active_segments(clip)
    if not active:
        return [{"onset": 0.0, "offset": clip.duration, "label": "silence"}]
    merged = merge_segments(active, clip.duration)
    silences: list[dict[str, float]] = []
    cursor = 0.0
    for seg in merged:
        if float(seg["onset"]) > cursor:
            silences.append({"onset": cursor, "offset": float(seg["onset"]), "label": "silence"})
        cursor = max(cursor, float(seg["offset"]))
    if cursor < clip.duration:
        silences.append({"onset": cursor, "offset": clip.duration, "label": "silence"})
    return [seg for seg in silences if seg["offset"] - seg["onset"] >= 0.05]


def merge_segments(segments: list[dict[str, Any]], duration: float) -> list[dict[str, float]]:
    ordered = sorted(segments, key=lambda seg: float(seg["onset"]))
    merged: list[dict[str, float]] = []
    for seg in ordered:
        onset = max(0.0, min(duration, float(seg["onset"])))
        offset = max(onset, min(duration, float(seg["offset"])))
        if not merged or onset > merged[-1]["offset"]:
            merged.append({"onset": onset, "offset": offset})
        else:
            merged[-1]["offset"] = max(merged[-1]["offset"], offset)
    return merged


def time_range_options(duration: float, answer_segment: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    answer = format_range(float(answer_segment["onset"]), float(answer_segment["offset"]))
    options = range_distractors(duration, float(answer_segment["onset"]), float(answer_segment["offset"]), rng) + [answer]
    return {"options": options, "answer": answer}


def range_distractors(duration: float, onset: float, offset: float, rng: random.Random) -> list[str]:
    width = max(0.25, min(2.0, offset - onset))
    candidates = []
    for shift in (-2.0 * width, -width, width, 2.0 * width, duration * 0.25, duration * 0.5):
        start = max(0.0, min(max(0.0, duration - width), onset + shift))
        candidates.append(format_range(start, min(duration, start + width)))
    rng.shuffle(candidates)
    return candidates[:3]


def time_point_distractors(duration: float, answer_time: float, rng: random.Random) -> list[str]:
    candidates = [
        quantized_time(max(0.0, answer_time - 1.0)),
        quantized_time(min(duration, answer_time + 1.0)),
        quantized_time(duration * 0.25),
        quantized_time(duration * 0.75),
    ]
    rng.shuffle(candidates)
    return candidates[:3]


def structure_description(active: list[dict[str, Any]]) -> str:
    merged = merge_segments(active, max(float(seg["offset"]) for seg in active))
    if len(merged) <= 1:
        return "one continuous active region"
    first_onset = float(merged[0]["onset"])
    last_offset = float(merged[-1]["offset"])
    duration = max(last_offset, 1.0)
    if last_offset < duration * 0.4:
        return "active sound mainly at the beginning"
    if first_onset > duration * 0.6:
        return "active sound mainly near the end"
    return "several separated active regions"


def dedupe_options(options: list[str], answer: str) -> list[str]:
    output = [answer]
    for option in options:
        text = str(option)
        if text not in output:
            output.append(text)
    return output


def clean_timestamps(timestamps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for seg in timestamps:
        output.append(
            {
                "onset": round(float(seg.get("onset", 0.0)), 3),
                "offset": round(float(seg.get("offset", 0.0)), 3),
                "label": str(seg.get("label", "")),
            }
        )
    return output


def audio_info(path: Path) -> tuple[int, float]:
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return int(info.samplerate), float(info.frames) / float(info.samplerate)
    except Exception:
        return 16000, 0.0


def safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def quantized_time(value: float) -> str:
    return f"{value:.1f} s"


def format_range(onset: float, offset: float) -> str:
    return f"{onset:.1f}-{offset:.1f} s"


def safe_id(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in value)[:80]


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_report(
    rows_by_split: dict[str, list[dict[str, Any]]],
    clips_by_split: dict[str, list[Clip]],
    output_paths: dict[str, Path],
    path: Path,
) -> None:
    lines = ["# Structure V2 Manifest Report", ""]
    for split, rows in rows_by_split.items():
        template_counts = Counter(row["template_type"] for row in rows)
        letter_counts = Counter(row["answer_letter"] for row in rows)
        dataset_counts = Counter(row["dataset"] for row in rows)
        lines.extend(
            [
                f"## {split}",
                "",
                f"- output: `{output_paths[split]}`",
                f"- examples: {len(rows)}",
                f"- unique source clips: {len(clips_by_split.get(split, []))}",
                f"- datasets: `{dict(dataset_counts)}`",
                f"- answer letters: `{dict(letter_counts)}`",
                f"- template counts: `{dict(template_counts)}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Notes",
            "",
            "- Source clips are split before example generation, so identical audio paths do not cross train/val/test.",
            "- VAD provides real speech/silence timestamps. DCASE in the current local export mostly has clip-level event labels, so its boundary templates are coarse.",
            "- Multiple MCQ templates are generated per source clip to reach useful validation size from a small number of available clips.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
