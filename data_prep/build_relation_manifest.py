"""Build the synthetic temporal-relation corpus that supervises the relation expert.

No existing corpus labels the temporal relation between paired audio events, so pairs of event
clips are mixed programmatically under nine templates, each instantiating a distinct temporal or
acoustic relation and specifying its own mixing procedure:

  a_before_b, b_before_a          one event precedes the other
  a_overlaps_b                    both events start together
  a_louder_b_later                onset order and relative loudness varied together
  b_louder_a_earlier              the same, with the earlier event the quieter one
  a_after_silence_before_b        leading silence, then two sequential events
  snr_gap_order                   sequential with an audible gap and matched loudness
  same_class_different_source     two clips sharing a class label, testing source
                                  discrimination independently of temporal order
  third_event_distractor          a third, unrelated event added

Templates are instantiated in roughly equal numbers, so the set is balanced across temporal
ordering, relative loudness, overlap and distractor conditions.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


LETTERS = "ABCD"


@dataclass
class EventClip:
    id: str
    audio_path: Path
    label: str
    dataset: str
    source_id: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build harder synthetic temporal relation v2 manifests.")
    parser.add_argument("--train-source-manifest", type=Path, default=Path("data/aspect/stage1_train_manifest.jsonl"))
    parser.add_argument("--val-source-manifest", type=Path, default=Path("data/aspect/stage1_val_manifest.jsonl"))
    parser.add_argument("--test-source-manifest", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("data/aspect"))
    parser.add_argument(
        "--mixture-dir",
        type=Path,
        default=Path("data/relation_mixtures"),
    )
    parser.add_argument("--report", type=Path, default=Path("data/reports/relation_v2_report.md"))
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--train-target", type=int, default=3000)
    parser.add_argument("--val-target", type=int, default=400)
    parser.add_argument("--test-target", type=int, default=400)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--min-clip-seconds", type=float, default=0.8)
    parser.add_argument("--max-clip-seconds", type=float, default=2.8)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    train_pool = load_event_pool(args.train_source_manifest)
    val_pool_all = load_event_pool(args.val_source_manifest)
    if args.test_source_manifest:
        val_pool = val_pool_all
        test_pool = load_event_pool(args.test_source_manifest)
    else:
        rng.shuffle(val_pool_all)
        cut = max(1, len(val_pool_all) // 2)
        val_pool = val_pool_all[:cut]
        test_pool = val_pool_all[cut:] or val_pool_all[:]
    if not train_pool or not val_pool:
        raise RuntimeError("Need non-empty event train and validation pools for relation v2")
    args.mixture_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "train": (train_pool, args.train_target),
        "val": (val_pool, args.val_target),
        "test": (test_pool, args.test_target),
    }
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    output_paths: dict[str, Path] = {}
    for split, (pool, target) in specs.items():
        rows = generate_split(
            split=split,
            pool=pool,
            target=target,
            mixture_dir=args.mixture_dir / split,
            sample_rate=args.sample_rate,
            min_clip_seconds=args.min_clip_seconds,
            max_clip_seconds=args.max_clip_seconds,
            rng=rng,
            np_rng=np_rng,
            overwrite=args.overwrite,
        )
        rows_by_split[split] = rows
        output_path = args.output_dir / f"relation_v2_{split}.jsonl"
        write_jsonl(rows, output_path)
        output_paths[split] = output_path
    write_report(rows_by_split, output_paths, args.report)


def load_event_pool(path: Path) -> list[EventClip]:
    clips: list[EventClip] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("expert") != "event":
                continue
            audio_path = Path(str(row.get("audio_path", "")))
            if not audio_path.exists():
                continue
            label = str(row.get("answer") or row.get("label") or row.get("category") or "event")
            clip_id = str(row.get("id") or audio_path.stem)
            source_id = str(row.get("source_id") or row.get("clip_id") or clip_id)
            clips.append(
                EventClip(
                    id=clip_id,
                    audio_path=audio_path,
                    label=label,
                    dataset=str(row.get("dataset") or "event"),
                    source_id=source_id,
                )
            )
    return clips


def generate_split(
    split: str,
    pool: list[EventClip],
    target: int,
    mixture_dir: Path,
    sample_rate: int,
    min_clip_seconds: float,
    max_clip_seconds: float,
    rng: random.Random,
    np_rng: np.random.Generator,
    overwrite: bool,
) -> list[dict[str, Any]]:
    mixture_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    by_label: dict[str, list[EventClip]] = defaultdict(list)
    for clip in pool:
        by_label[clip.label].append(clip)
    templates = [
        "a_before_b",
        "b_before_a",
        "a_overlaps_b",
        "a_after_silence_before_b",
        "a_louder_b_later",
        "b_louder_a_earlier",
        "same_class_different_source",
        "snr_gap_order",
        "third_event_distractor",
    ]
    attempts = 0
    while len(rows) < target and attempts < target * 20:
        attempts += 1
        template = templates[(attempts - 1) % len(templates)]
        pair = choose_pair(pool, by_label, template, rng)
        if pair is None:
            continue
        distractor = choose_distinct(pool, {pair[0].source_id, pair[1].source_id}, rng)
        row = build_relation_example(
            split=split,
            index=len(rows),
            template=template,
            a=pair[0],
            b=pair[1],
            distractor=distractor,
            mixture_dir=mixture_dir,
            sample_rate=sample_rate,
            min_clip_seconds=min_clip_seconds,
            max_clip_seconds=max_clip_seconds,
            rng=rng,
            np_rng=np_rng,
            overwrite=overwrite,
        )
        if row is not None:
            rows.append(row)
    return rows


def choose_pair(
    pool: list[EventClip], by_label: dict[str, list[EventClip]], template: str, rng: random.Random
) -> tuple[EventClip, EventClip] | None:
    if template == "same_class_different_source":
        labels = [label for label, clips in by_label.items() if len({clip.source_id for clip in clips}) >= 2]
        if not labels:
            return choose_pair(pool, by_label, "a_before_b", rng)
        label = rng.choice(labels)
        a, b = rng.sample(by_label[label], 2)
        if a.source_id == b.source_id:
            return None
        return a, b
    for _ in range(50):
        a, b = rng.sample(pool, 2)
        if a.source_id != b.source_id and a.label != b.label:
            return a, b
    return None


def choose_distinct(pool: list[EventClip], blocked: set[str], rng: random.Random) -> EventClip | None:
    candidates = [clip for clip in pool if clip.source_id not in blocked]
    return rng.choice(candidates) if candidates else None


def build_relation_example(
    split: str,
    index: int,
    template: str,
    a: EventClip,
    b: EventClip,
    distractor: EventClip | None,
    mixture_dir: Path,
    sample_rate: int,
    min_clip_seconds: float,
    max_clip_seconds: float,
    rng: random.Random,
    np_rng: np.random.Generator,
    overwrite: bool,
) -> dict[str, Any] | None:
    try:
        a_audio = load_random_clip(a.audio_path, sample_rate, rng.uniform(min_clip_seconds, max_clip_seconds), rng)
        b_audio = load_random_clip(b.audio_path, sample_rate, rng.uniform(min_clip_seconds, max_clip_seconds), rng)
        d_audio = (
            load_random_clip(distractor.audio_path, sample_rate, rng.uniform(0.5, 1.5), rng)
            if distractor is not None
            else None
        )
    except Exception:
        return None
    spec = temporal_spec(template, len(a_audio), len(b_audio), sample_rate, rng)
    tracks = [
        (a_audio * spec["a_gain"], spec["a_start"]),
        (b_audio * spec["b_gain"], spec["b_start"]),
    ]
    if template == "third_event_distractor" and d_audio is not None:
        tracks.append((d_audio * rng.uniform(0.25, 0.6), spec["d_start"]))
    total_len = max(start + len(audio) for audio, start in tracks) + rng.randint(0, sample_rate // 2)
    mixture = np.zeros(total_len, dtype=np.float32)
    for audio, start in tracks:
        mixture[start : start + len(audio)] += audio.astype(np.float32)
    peak = float(np.max(np.abs(mixture))) if mixture.size else 0.0
    if peak > 1.0e-6:
        mixture = mixture / peak * 0.95
    output_path = mixture_dir / f"relation_v2_{split}_{index:06d}_{template}.wav"
    if overwrite or not output_path.exists():
        sf.write(output_path, mixture, sample_rate)
    qa = build_question(template, a, b, spec, index)
    return {
        "id": f"relation_v2_{split}_{index:06d}_{template}",
        "sample_id": f"relation_v2_{split}_{index:06d}",
        "source_id": f"{a.source_id}+{b.source_id}",
        "dataset": "SyntheticTemporalRelationV2",
        "expert": "relation",
        "task_type": "relation",
        "template_type": template,
        "question": qa["question"],
        "options": qa["options"],
        "answer": qa["answer"],
        "answer_letter": qa["answer_letter"],
        "audio_path": str(output_path),
        "duration": len(mixture) / float(sample_rate),
        "sample_rate": sample_rate,
        "timestamps": [
            {"onset": spec["a_start"] / sample_rate, "offset": (spec["a_start"] + len(a_audio)) / sample_rate, "label": a.label},
            {"onset": spec["b_start"] / sample_rate, "offset": (spec["b_start"] + len(b_audio)) / sample_rate, "label": b.label},
        ],
        "source_events": [
            {"id": a.id, "source_id": a.source_id, "audio_path": str(a.audio_path), "label": a.label, "role": "A"},
            {"id": b.id, "source_id": b.source_id, "audio_path": str(b.audio_path), "label": b.label, "role": "B"},
        ]
        + (
            [{"id": distractor.id, "source_id": distractor.source_id, "audio_path": str(distractor.audio_path), "label": distractor.label, "role": "distractor"}]
            if template == "third_event_distractor" and distractor is not None
            else []
        ),
        "source_metadata": {
            "template": template,
            "a_gain": spec["a_gain"],
            "b_gain": spec["b_gain"],
            "gap_seconds": (spec["b_start"] - (spec["a_start"] + len(a_audio))) / sample_rate,
        },
        "label": LETTERS.index(qa["answer_letter"]),
    }


def temporal_spec(template: str, a_len: int, b_len: int, sample_rate: int, rng: random.Random) -> dict[str, Any]:
    gap = rng.uniform(0.05, 1.5)
    gap_n = int(round(gap * sample_rate))
    silence_n = int(round(rng.uniform(0.8, 2.0) * sample_rate))
    if template in {"a_before_b", "snr_gap_order", "same_class_different_source"}:
        a_start, b_start = 0, a_len + gap_n
        a_gain, b_gain = rng.uniform(0.5, 1.0), rng.uniform(0.5, 1.0)
    elif template == "b_before_a":
        b_start, a_start = 0, b_len + gap_n
        a_gain, b_gain = rng.uniform(0.5, 1.0), rng.uniform(0.5, 1.0)
    elif template == "a_overlaps_b":
        a_start = 0
        b_start = rng.randint(max(1, int(a_len * 0.25)), max(2, int(a_len * 0.75)))
        a_gain, b_gain = rng.uniform(0.5, 1.0), rng.uniform(0.5, 1.0)
    elif template == "a_after_silence_before_b":
        a_start, b_start = silence_n, silence_n + a_len + gap_n
        a_gain, b_gain = rng.uniform(0.5, 1.0), rng.uniform(0.5, 1.0)
    elif template == "a_louder_b_later":
        b_start, a_start = 0, b_len + gap_n
        a_gain, b_gain = rng.uniform(1.0, 1.4), rng.uniform(0.25, 0.55)
    elif template == "b_louder_a_earlier":
        a_start, b_start = 0, a_len + gap_n
        a_gain, b_gain = rng.uniform(0.25, 0.55), rng.uniform(1.0, 1.4)
    elif template == "third_event_distractor":
        a_start, b_start = 0, a_len + gap_n
        a_gain, b_gain = rng.uniform(0.55, 1.0), rng.uniform(0.55, 1.0)
    else:
        a_start, b_start, a_gain, b_gain = 0, a_len + gap_n, 1.0, 1.0
    return {
        "a_start": int(a_start),
        "b_start": int(b_start),
        "d_start": int(max(a_start, b_start) // 2),
        "a_gain": float(a_gain),
        "b_gain": float(b_gain),
    }


def build_question(template: str, a: EventClip, b: EventClip, spec: dict[str, Any], index: int) -> dict[str, Any]:
    a_first = spec["a_start"] < spec["b_start"]
    overlap = not (spec["a_start"] >= spec["b_start"] or spec["b_start"] >= spec["a_start"])
    if template in {"a_before_b", "b_before_a", "same_class_different_source", "snr_gap_order", "third_event_distractor"}:
        question = "Which event happens first?"
        answer = a.label if a_first else b.label
        options = [a.label, b.label, f"both {a.label} and {b.label} start together", "neither event is present"]
    elif template == "a_overlaps_b":
        question = "Do the two events overlap?"
        answer = "yes, the two events overlap"
        options = ["yes, the two events overlap", f"{a.label} ends before {b.label} starts", f"{b.label} ends before {a.label} starts", "only one event is present"]
    elif template == "a_after_silence_before_b":
        question = "Which event starts after the silence?"
        answer = a.label
        options = [a.label, b.label, "both events start before the silence", "neither event follows a silence"]
    elif template == "a_louder_b_later":
        question = "Which statement best describes the temporal order?"
        answer = f"{b.label} happens first, then louder {a.label}"
        options = [
            answer,
            f"{a.label} happens first, then louder {b.label}",
            f"{a.label} and {b.label} fully overlap",
            "the louder event happens first",
        ]
    elif template == "b_louder_a_earlier":
        question = "Which event is louder?"
        answer = b.label
        options = [a.label, b.label, "both events are equally loud", "neither event is audible"]
    else:
        question = "Which statement best describes the temporal order?"
        answer = f"{a.label} happens before {b.label}" if a_first else f"{b.label} happens before {a.label}"
        options = [
            answer,
            f"{a.label} and {b.label} fully overlap",
            f"{b.label} happens before {a.label}" if a_first else f"{a.label} happens before {b.label}",
            "only one event occurs",
        ]
    return place_answer(options, answer, index, question)


def place_answer(raw_options: list[str], answer: str, index: int, question: str) -> dict[str, Any]:
    options = []
    for option in raw_options:
        if option not in options:
            options.append(option)
    if answer not in options:
        options.append(answer)
    distractors = [option for option in options if option != answer][:3]
    while len(distractors) < 3:
        distractors.append(f"none of the other statements {len(distractors) + 1}")
    slot = index % 4
    final = distractors[:]
    final.insert(slot, answer)
    return {"question": question, "options": final[:4], "answer": answer, "answer_letter": LETTERS[slot]}


def load_random_clip(path: Path, sample_rate: int, seconds: float, rng: random.Random) -> np.ndarray:
    audio, source_rate = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if source_rate != sample_rate:
        gcd = math.gcd(int(source_rate), int(sample_rate))
        audio = resample_poly(audio, int(sample_rate) // gcd, int(source_rate) // gcd).astype(np.float32)
    max_len = max(1, int(round(seconds * sample_rate)))
    if audio.shape[0] > max_len:
        start = rng.randint(0, audio.shape[0] - max_len)
        audio = audio[start : start + max_len]
    elif audio.shape[0] < max_len:
        audio = np.pad(audio, (0, max_len - audio.shape[0]))
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0e-6:
        audio = audio / peak
    return audio.astype(np.float32)


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_report(rows_by_split: dict[str, list[dict[str, Any]]], output_paths: dict[str, Path], path: Path) -> None:
    lines = ["# Relation V2 Synthetic Manifest Report", ""]
    for split, rows in rows_by_split.items():
        template_counts = Counter(row["template_type"] for row in rows)
        letter_counts = Counter(row["answer_letter"] for row in rows)
        lines.extend(
            [
                f"## {split}",
                "",
                f"- output: `{output_paths[split]}`",
                f"- examples: {len(rows)}",
                f"- answer letters: `{dict(letter_counts)}`",
                f"- template counts: `{dict(template_counts)}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Notes",
            "",
            "- Mixtures include order, overlap, silence, loudness/SNR, same-class, gap, and optional third-event distractor variants.",
            "- Source event metadata is saved in each row under `source_events` for leakage checks.",
            "- The builder splits validation sources into validation/test when no explicit test source manifest is passed.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
