"""Summarise the per-question attention records into the stage-by-stage table and figure.

    python -m fame.analysis.attention_table \\
        base=attn_base.jsonl "low level=attn_stage2.jsonl" ... --out-md table.md --out-png fig.png
"""
from __future__ import annotations

import argparse
import json

import numpy as np

COMPONENTS = ["audio", "text", "expert"]


def load(path: str) -> np.ndarray:
    """(n_questions, n_layers, 3) attention shares."""
    return np.array([json.loads(line)["attn"] for line in open(path)], dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rows", nargs="+", metavar="LABEL=FILE")
    parser.add_argument("--out-md", default=None)
    parser.add_argument("--out-png", default=None)
    args = parser.parse_args()

    stages = [(row.split("=", 1)[0], load(row.split("=", 1)[1])) for row in args.rows]

    lines = ["| stage | audio | text | expert | audio + expert |", "|---|---|---|---|---|"]
    for label, data in stages:
        mean = data.mean(axis=(0, 1)) * 100          # over questions and layers
        lines.append(f"| {label} | {mean[0]:.2f}% | {mean[1]:.2f}% | {mean[2]:.2f}% | "
                     f"{mean[0] + mean[2]:.2f}% |")
    lines += ["", "| stage | " + " | ".join(f"layer 0 {c}" for c in COMPONENTS) + " |",
              "|---|" + "---|" * len(COMPONENTS)]
    for label, data in stages:
        layer0 = data[:, 0, :].mean(axis=0) * 100
        lines.append(f"| {label} | " + " | ".join(f"{v:.2f}%" for v in layer0) + " |")
    table = "\n".join(lines) + "\n"
    print(table)
    if args.out_md:
        open(args.out_md, "w").write(table)

    if args.out_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        width = 0.8 / len(stages)
        for i, (label, data) in enumerate(stages):
            mean = data.mean(axis=(0, 1)) * 100
            axes[0].bar(np.arange(3) + i * width, mean, width, label=label)
            axes[1].plot(data[:, :, 2].mean(axis=0) * 100, label=label)
        axes[0].set_xticks(np.arange(3) + 0.4 - width / 2)
        axes[0].set_xticklabels(COMPONENTS)
        axes[0].set_ylabel("mean attention share (%)")
        axes[0].set_title("averaged over all layers")
        axes[0].legend(fontsize=8)
        axes[1].set_xlabel("LLM layer")
        axes[1].set_ylabel("expert-token share (%)")
        axes[1].set_title("expert-token share by layer")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.out_png, dpi=180)
        print(f"[attention] wrote {args.out_png}")


if __name__ == "__main__":
    main()
