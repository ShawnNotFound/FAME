"""Merge the aspect manifests with the MusicBench slice into the Stage 2 training manifest.

Stage 1 trains on the aspect-labelled corpora alone. Stage 2 adds MusicBench, because the
aspect corpora cover speech and general audio but almost no music, and the router has to route
music questions too.

Also normalises the auxiliary label: rows with no integer aspect class get -100, so the
classification loss skips them while the answer loss still trains on them. Rows are validated
against the fields the dataset requires and de-duplicated by id.

    python data_prep/build_router_manifest.py \
      --train data/aspect/aspect_train_manifest.jsonl \
              data/musicbench/musicbench_structure_train_manifest.jsonl \
      --val   data/aspect/aspect_val_manifest.jsonl \
              data/musicbench/musicbench_structure_val_manifest.jsonl \
      --out-dir data/router
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from fame.data.manifest import EXPERT_TO_ID

REQUIRED = ("audio_path", "dataset", "expert", "task_type", "question")
AUX_IGNORE_INDEX = -100


def load_validated(paths: list[Path], drop_missing_audio: bool) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    stats = collections.Counter()
    seen_ids: set[str] = set()
    for path in paths:
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            missing = [k for k in REQUIRED if not row.get(k)]
            if missing:
                stats[f"skip_missing_{missing[0]}"] += 1
                continue
            if row["expert"] not in EXPERT_TO_ID:
                stats["skip_bad_expert"] += 1
                continue
            rid = str(row.get("id") or f"{row['audio_path']}::{row['question']}")
            if rid in seen_ids:
                stats["skip_dup_id"] += 1
                continue
            row["id"] = rid
            seen_ids.add(rid)
            if drop_missing_audio and not Path(row["audio_path"]).exists():
                stats["skip_no_audio_file"] += 1
                continue
            # Normalize aux label: keep integer labels, else ignore index.
            label = row.get("label")
            row["label"] = int(label) if isinstance(label, int) else AUX_IGNORE_INDEX
            rows.append(row)
            stats["kept"] += 1
    return rows, dict(stats)


def report(rows: list[dict], split: str) -> None:
    by_expert = collections.Counter(r["expert"] for r in rows)
    by_source = collections.Counter(str(r.get("source") or r.get("dataset")) for r in rows)
    n_aux = sum(1 for r in rows if r["label"] != AUX_IGNORE_INDEX)
    print(f"[{split}] total={len(rows)} | with_aux_label={n_aux} | "
          f"no_aux_label={len(rows) - n_aux}")
    print(f"[{split}] per expert : {dict(by_expert)}")
    print(f"[{split}] per source : {dict(by_source)}")


def write(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, nargs="+", required=True)
    ap.add_argument("--val", type=Path, nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("data/router"))
    ap.add_argument("--drop-missing-audio", action="store_true",
                    help="skip rows whose audio file is absent (verifies paths; slow on /data2)")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, paths in (("train", args.train), ("val", args.val)):
        rows, stats = load_validated(paths, args.drop_missing_audio)
        rng.shuffle(rows)
        out = args.out_dir / f"router_{split}_manifest.jsonl"
        write(rows, out)
        report(rows, split)
        print(f"[{split}] filters: {stats}")
        print(f"[{split}] -> {out}\n")


if __name__ == "__main__":
    main()
