"""Build the strict four-choice ADQA evaluation manifest.

Selection rule, fixed before scoring: exactly four options, all four distinct after NFKC, case
and whitespace normalisation, the normalised answer matching exactly one of them, and the
referenced audio present and non-empty. The output carries a sha256 of itself and a report of
what each rule removed.
"""
#!/usr/bin/env python3
"""Build the preregistered strict four-choice ADQA-Bench evaluation manifest."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path


REVISION = "963aa1c221fa93c505b45f58774594fc23a56656"
DATA_ROOT = Path("data/raw/adqa_bench")
OUTPUT_DIR = Path(
    "data/benchmarks/adqa"
)
LETTERS = "ABCD"


def normalize(text: object) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(text)).split()).casefold()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    source = DATA_ROOT / "eval.jsonl"
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept: list[dict] = []
    removed = Counter()

    for row in rows:
        options = [str(value).strip() for value in row.get("multi_choice") or []]
        normalized_options = [normalize(value) for value in options]
        answer_norm = normalize(row.get("answer", ""))
        if len(options) != 4:
            removed[f"option_count_{len(options)}"] += 1
            continue
        if len(set(normalized_options)) != 4:
            removed["non_unique_options"] += 1
            continue
        matches = [index for index, value in enumerate(normalized_options) if value == answer_norm]
        if len(matches) != 1:
            removed[f"answer_match_count_{len(matches)}"] += 1
            continue
        audio_path = DATA_ROOT / str(row["audio_path"])
        if not audio_path.is_file() or audio_path.stat().st_size <= 0:
            removed["missing_or_empty_audio"] += 1
            continue
        answer_index = matches[0]
        kept.append(
            {
                "id": f"adqa_{row['id']}",
                "source_id": row["id"],
                "audio_path": str(audio_path.resolve()),
                "dataset": "ADQA-Bench-strict4",
                "source_dataset": "ADQA-Bench",
                "dataset_revision": REVISION,
                "expert": "structure",
                "task_type": "qa",
                "question": str(row["question_text"]).strip(),
                "options": options,
                "answer": options[answer_index],
                "answer_letter": LETTERS[answer_index],
                "answer_index": answer_index,
                "label": answer_index,
                "category": "adqa",
            }
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = OUTPUT_DIR / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    letter_counts = Counter(row["answer_letter"] for row in kept)
    report = {
        "schema": "adqa-bench-strict4-filter-v1",
        "source_repo": "Harland/ADQA-Bench",
        "source_revision": REVISION,
        "source_manifest": str(source),
        "source_manifest_sha256": file_sha256(source),
        "source_rows": len(rows),
        "kept_rows": len(kept),
        "removed": dict(sorted(removed.items())),
        "answer_letter_counts": dict(sorted(letter_counts.items())),
        "answer_letter_percent": {
            key: 100.0 * value / len(kept) for key, value in sorted(letter_counts.items())
        },
        "manifest": str(manifest),
        "manifest_sha256": file_sha256(manifest),
        "strict_rule": (
            "exactly four choices; four NFKC/whitespace/case-normalized choices are "
            "distinct; normalized answer matches exactly one choice; audio exists and is nonempty"
        ),
    }
    report_path = OUTPUT_DIR / "filter_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
