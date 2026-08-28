"""Accuracy metrics and the per-benchmark reporting policy.

MMAU-Pro, MuChoMusic and ADQA are four-choice and are reported as raw accuracy.

Clotho-AQA is binary and its gold labels are 515 Yes / 105 No, so a model that always answers
Yes scores 83.06 raw. Raw accuracy on that benchmark therefore rewards collapsing onto the
majority class, and Clotho is reported as ``balanced``: the macro-average of per-gold-class
recall over the classes with at least ``MIN_CLASS_N`` items. A constant predictor scores
50.00 under that metric regardless of how skewed the manifest is.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Any

MIN_CLASS_N = 20

# benchmark -> the metric its number is reported under
REPORTED_METRIC = {"MMAU": "raw", "MuCho": "raw", "Clotho": "balanced", "ADQA": "raw"}

# best constant-answer score under each benchmark's own reported metric
CONSTANT_BASELINE = {"MMAU": 34.29, "MuCho": 27.80, "Clotho": 50.00, "ADQA": 26.32}


def score_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Raw accuracy, balanced accuracy, per-class recall and the prediction histogram."""
    per_class: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    predictions: collections.Counter = collections.Counter()
    for row in rows:
        gold = str(row["gold"]).strip().upper()
        per_class[gold][1] += 1
        per_class[gold][0] += int(bool(row["correct"]))
        predictions[str(row.get("pred", "")).strip().upper()] += 1
    n = len(rows)
    recalls = {g: 100.0 * c / t for g, (c, t) in per_class.items() if t >= MIN_CLASS_N}
    top_gold = max(per_class, key=lambda g: per_class[g][1]) if per_class else None
    return {
        "n": n,
        "raw": 100.0 * sum(c for c, _ in per_class.values()) / max(n, 1),
        "balanced": sum(recalls.values()) / len(recalls) if recalls else float("nan"),
        "recall": recalls,
        "predicted": dict(predictions.most_common()),
        "constant_answer": 100.0 * per_class[top_gold][1] / max(n, 1) if top_gold else 0.0,
    }


def reported(benchmark: str, scores: dict[str, Any]) -> float:
    return float(scores[REPORTED_METRIC.get(benchmark, "raw")])


def score_dump(path: str | Path, benchmark: str) -> dict[str, Any]:
    rows = [json.loads(line) for line in open(path)]
    scores = score_rows(rows)
    scores["benchmark"] = benchmark
    scores["reported"] = reported(benchmark, scores)
    scores["metric"] = REPORTED_METRIC.get(benchmark, "raw")
    return scores


def format_scores(benchmark: str, scores: dict[str, Any]) -> str:
    recalls = " ".join(f"{g}:{v:.1f}" for g, v in sorted(scores["recall"].items()))
    return (
        f"[{benchmark}] {scores['metric']} {scores['reported']:.2f} "
        f"(n={scores['n']}, raw {scores['raw']:.2f}, balanced {scores['balanced']:.2f}, "
        f"recall {recalls}, best-constant {scores['constant_answer']:.2f})"
    )
