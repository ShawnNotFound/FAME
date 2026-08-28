"""Build a music *reasoning* training manifest from MusicBench structured attributes.

Why: the MoE's music side is weak because its only music data is NSynth (13-way
instrument-ID classification). MMAU music needs structure/attribute reasoning
(tempo, key, meter, chords). MusicBench (amaai-lab/MusicBench, already downloaded)
ships machine-extracted structured fields per clip, so we can compute ground-truth
MCQs with NO LLM labeling and NO MMAU contamination -- the music analogue of the
OpenAQA temporal converter.

Each MusicBench JSONL record carries:
  location   relative wav path (under the extracted MusicBench dir)
  prompt_bpm "The bpm is 112.0."
  prompt_key "The key of this song is E major."
  prompt_bt  "The beat counts to 4."          (beats per bar -> time signature)
  beats      [[beat_times...], [beat_positions...]]
  prompt_ch / chords ...                       (chord progression)
Attributes are correct for each clip including the tempo/pitch-augmented ones, so
we use all clips by default.

We emit music-structure MCQs (expert=structure) with computable answers:
  - tempo bucket (from bpm)
  - musical key (from key)
  - beats per bar / meter (from prompt_bt)
These map to the `structure` expert (musical structure reasoning). Output schema
matches AudioManifestDataset: id, audio_path, dataset, source, expert, task_type,
question, options, answer, answer_letter, all_labels.

    python data_prep/build_musicbench_manifest.py \
    --musicbench-dir data/raw/musicbench \
    --out-dir data/musicbench \
    --mode full        # or --mode test for a quick 200-row sample
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

# Distractor pools for computable music attributes.
KEYS_MAJOR = ["C major", "G major", "D major", "A major", "E major", "F major",
              "B major", "Bb major", "Eb major", "Ab major", "Db major", "F# major"]
KEYS_MINOR = ["A minor", "E minor", "B minor", "D minor", "G minor", "C minor",
              "F minor", "F# minor", "C# minor", "Bb minor", "G# minor", "Eb minor"]
TEMPO_BUCKETS = [
    ("very slow (under 60 BPM)", 0, 60),
    ("slow (60-90 BPM)", 60, 90),
    ("moderate (90-120 BPM)", 90, 120),
    ("fast (120-150 BPM)", 120, 150),
    ("very fast (over 150 BPM)", 150, 10_000),
]
METERS = ["2", "3", "4", "6"]


def parse_bpm(rec: dict) -> float | None:
    m = re.search(r"bpm is\s*([0-9]+(?:\.[0-9]+)?)", rec.get("prompt_bpm", ""), re.I)
    return float(m.group(1)) if m else None


def parse_key(rec: dict) -> str | None:
    m = re.search(r"key of this song is\s+([A-G][#b]?\s*(?:major|minor))", rec.get("prompt_key", ""), re.I)
    if not m:
        return None
    return m.group(1).strip().replace("Major", "major").replace("Minor", "minor")


def parse_beats_per_bar(rec: dict) -> int | None:
    m = re.search(r"beat counts to\s*([0-9]+)", rec.get("prompt_bt", ""), re.I)
    if m:
        return int(m.group(1))
    # fall back to max beat-position in the beats array
    beats = rec.get("beats")
    if isinstance(beats, list) and len(beats) == 2 and beats[1]:
        try:
            return int(max(beats[1]))
        except (ValueError, TypeError):
            return None
    return None


def tempo_bucket(bpm: float) -> str:
    for label, lo, hi in TEMPO_BUCKETS:
        if lo <= bpm < hi:
            return label
    return TEMPO_BUCKETS[-1][0]


def mcq(question: str, answer: str, distractors: list[str], rng: random.Random) -> dict | None:
    pool = [d for d in distractors if d != answer]
    if len(pool) < 3:
        return None
    options = rng.sample(pool, 3) + [answer]
    rng.shuffle(options)
    return {
        "question": question,
        "options": options,
        "answer": answer,
        "answer_letter": chr(ord("A") + options.index(answer)),
        "all_labels": [answer],
    }


def build_rows(rec: dict, audio_root: Path, rng: random.Random) -> list[dict]:
    location = rec.get("location")
    if not location:
        return []
    audio_path = str((audio_root / location).resolve())
    base_id = re.sub(r"[^A-Za-z0-9_]", "_", str(location))
    rows: list[dict] = []

    def emit(spec: dict, kind: str) -> None:
        if spec is None:
            return
        rows.append({
            "id": f"musicbench_{kind}_{base_id}",
            "audio_path": audio_path,
            "dataset": "MusicBench",
            "source": "musicbench",
            "expert": "structure",          # music-structure reasoning
            "task_type": "qa",
            "question": spec["question"],
            "options": spec["options"],
            "answer": spec["answer"],
            "answer_letter": spec["answer_letter"],
            "all_labels": spec["all_labels"],
            "music_attribute": kind,
        })

    bpm = parse_bpm(rec)
    if bpm is not None:
        emit(mcq("What is the approximate tempo of this music?",
                 tempo_bucket(bpm), [b[0] for b in TEMPO_BUCKETS], rng), "tempo")
    key = parse_key(rec)
    if key is not None:
        pool = KEYS_MAJOR if "major" in key else KEYS_MINOR
        emit(mcq("What is the musical key of this piece?", key, pool, rng), "key")
    bpb = parse_beats_per_bar(rec)
    if bpb is not None:
        emit(mcq("How many beats are there in each bar (the meter) of this music?",
                 str(bpb), METERS, rng), "meter")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--musicbench-dir", type=Path, default=Path("data/raw/musicbench"))
    ap.add_argument("--audio-root", type=Path, default=None,
                    help="root the `location` field is relative to; "
                         "defaults to <musicbench-dir>/audio_root/datashare")
    ap.add_argument("--metadata", type=Path, default=None, help="defaults to <musicbench-dir>/MusicBench_train.json")
    ap.add_argument("--out-dir", type=Path, default=Path("data/musicbench"))
    ap.add_argument("--mode", choices=["test", "full"], default="test")
    ap.add_argument("--test-records", type=int, default=200)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--max-rows", type=int, default=None,
                    help="cap total MCQs (random subsample) to keep the structure "
                         "expert balanced with the other experts, e.g. 8000")
    ap.add_argument("--require-audio", action="store_true", help="skip rows whose wav is missing on disk")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    meta = args.metadata or (args.musicbench_dir / "MusicBench_train.json")
    audio_root = args.audio_root or (args.musicbench_dir / "audio_root" / "datashare")
    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[musicbench] audio root: {audio_root}")

    rows: list[dict] = []
    seen_audio: set[str] = set()
    n_records = 0
    with meta.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            n_records += 1
            rec = json.loads(line)
            for row in build_rows(rec, audio_root, rng):
                if args.require_audio and not Path(row["audio_path"]).exists():
                    continue
                rows.append(row)
                seen_audio.add(row["audio_path"])
            if args.mode == "test" and n_records >= args.test_records:
                break

    rng.shuffle(rows)
    if args.max_rows and len(rows) > args.max_rows:
        rows = rows[: args.max_rows]
        print(f"[musicbench] capped to {len(rows)} MCQs (--max-rows {args.max_rows})")
    n_val = int(len(rows) * args.val_fraction)
    val, train = rows[:n_val], rows[n_val:]
    suffix = "_test" if args.mode == "test" else ""
    train_path = args.out_dir / f"musicbench_structure_train_manifest{suffix}.jsonl"
    val_path = args.out_dir / f"musicbench_structure_val_manifest{suffix}.jsonl"
    for path, items in ((train_path, train), (val_path, val)):
        with path.open("w") as fh:
            for r in items:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    import collections
    by_kind = collections.Counter(r["music_attribute"] for r in rows)
    print(f"[musicbench] records read: {n_records} | MCQs: {len(rows)} "
          f"(train {len(train)} / val {len(val)}) over {len(seen_audio)} clips")
    print(f"[musicbench] by attribute: {dict(by_kind)}")
    print(f"[musicbench] -> {train_path}")
    if args.mode == "test":
        for r in rows[:6]:
            print(f"  [{r['music_attribute']}] {r['question']}  ans={r['answer']}  opts={r['options']}")


if __name__ == "__main__":
    main()
