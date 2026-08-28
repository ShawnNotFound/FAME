#!/usr/bin/env python
"""Take a seeded random subset of a manifest.

Used to build the pool the auxiliary correctness objective draws its labels from: the
correctness signal comes from running `fame.eval.eval_fame` over this subset with the
mid-level checkpoint and keeping its per-item dump.

    python data_prep/sample_manifest.py --manifest data/router/router_train_manifest.jsonl \\
        --n 4000 --out data/router/correctness_pool.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.manifest)]
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.n]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(f"[sample] wrote {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
