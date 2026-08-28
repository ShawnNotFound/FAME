"""Build a results table from per-item prediction dumps.

Every dump is named `<row>__<benchmark>.jsonl` inside one directory, so a table is fully
determined by the row order and the benchmark order. Each cell is reported under its
benchmark's own metric: raw accuracy, except Clotho AQA, which is reported balanced.

    python -m fame.analysis.results_table --preds preds/ladder \\
        --rows base,low_level,llm_lora,focus_aug,correctness,high_level \\
        --baseline base --out ladder.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

from fame.eval.metrics import CONSTANT_BASELINE, REPORTED_METRIC, score_dump


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preds", required=True, help="directory of <row>__<benchmark>.jsonl dumps")
    parser.add_argument("--rows", required=True, help="comma-separated row names, in table order")
    parser.add_argument("--benchmarks", default="MMAU,MuCho,Clotho,ADQA")
    parser.add_argument("--baseline", default=None,
                        help="row to report every other row's change against")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    preds = Path(args.preds)
    rows = [r.strip() for r in args.rows.split(",") if r.strip()]
    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]

    scores: dict[tuple[str, str], dict] = {}
    for row in rows:
        for benchmark in benchmarks:
            path = preds / f"{row}__{benchmark}.jsonl"
            if path.exists():
                scores[(row, benchmark)] = score_dump(path, benchmark)

    header = "| row | " + " | ".join(f"{b} ({REPORTED_METRIC.get(b, 'raw')})" for b in benchmarks) + " |"
    lines = [header, "|---|" + "---|" * len(benchmarks)]
    lines.append("| *constant-answer baseline* | "
                 + " | ".join(f"{CONSTANT_BASELINE.get(b, float('nan')):.2f}" for b in benchmarks) + " |")
    for row in rows:
        cells = []
        for benchmark in benchmarks:
            score = scores.get((row, benchmark))
            if score is None:
                cells.append("--")
                continue
            cell = f"{score['reported']:.2f}"
            base = scores.get((args.baseline, benchmark)) if args.baseline else None
            if base is not None and row != args.baseline:
                cell += f" ({score['reported'] - base['reported']:+.2f})"
            cells.append(cell)
        lines.append(f"| {row} | " + " | ".join(cells) + " |")

    missing = [f"{r}__{b}" for r in rows for b in benchmarks if (r, b) not in scores]
    if missing:
        lines += ["", f"Missing dumps: {', '.join(missing)}"]
    counts = {f"{r}__{b}": scores[(r, b)]["n"] for r, b in scores}
    lines += ["", "Item counts: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))]

    table = "\n".join(lines) + "\n"
    print(table)
    if args.out:
        Path(args.out).write_text(table)
        print(f"[results-table] wrote {args.out}")


if __name__ == "__main__":
    main()
