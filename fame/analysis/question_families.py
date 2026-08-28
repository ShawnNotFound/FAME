"""Which question families FAME improves, and which neither model can answer.

A "family" is the first four words of the question, which groups MMAU-Pro's templated items
without needing any extra annotation. Families are compared between two per-item prediction
dumps -- the native backbone and the FAME model -- and the tables list, per family, chance
level, both accuracies, and the change. Example items are printed with the option text each
model chose, so a family's behaviour can be inspected rather than inferred from a number.

    python -m fame.analysis.question_families --native native.jsonl --fame fame.jsonl \\
        --manifest .../mmau/manifest.jsonl --out question_families.md
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

MIN_N = 20           # a smaller family cannot show a stable accuracy
WIN_MARGIN = 10.0    # gain that makes a family a win
HARD_CEIL = 30.0     # both models at or below this: neither can solve it


def family(question: str, words: int = 4) -> str:
    return " ".join(question.lower().split()[:words])


def load(path: str) -> dict:
    return {row["qid"]: row for row in (json.loads(line) for line in open(path))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--native", required=True, help="per-item dump of the native backbone")
    parser.add_argument("--fame", required=True, help="per-item dump of the FAME model")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    fame, native = load(args.fame), load(args.native)
    manifest = {row["id"]: row for row in (json.loads(line) for line in open(args.manifest))}
    qids = [q for q in manifest if q in fame and q in native]

    families = collections.defaultdict(list)
    for qid in qids:
        families[family(manifest[qid]["question"])].append(qid)

    def accuracy(ids, dump):
        return 100.0 * sum(bool(dump[q]["correct"]) for q in ids) / len(ids)

    def chance(ids):
        return 100.0 * sum(1.0 / max(len(manifest[q]["options"]), 1) for q in ids) / len(ids)

    def constant_share(ids):
        counts = collections.Counter(manifest[q]["answer_letter"] for q in ids)
        return 100.0 * counts.most_common(1)[0][1] / len(ids)

    def option_text(row, letter):
        index = ord(str(letter).strip().upper()[:1]) - 65
        return row["options"][index] if 0 <= index < len(row["options"]) else f"<{letter}>"

    def examples(ids, kind, k=3):
        """kind='win': FAME right and native wrong. kind='hard': both wrong."""
        picked = []
        for qid in ids:
            ours, theirs = bool(fame[qid]["correct"]), bool(native[qid]["correct"])
            if kind == "win" and not (ours and not theirs):
                continue
            if kind == "hard" and (ours or theirs):
                continue
            row = manifest[qid]
            picked.append((row["question"].strip(), row["answer"],
                           option_text(row, native[qid]["pred"]), option_text(row, fame[qid]["pred"])))
            if len(picked) == k:
                break
        return picked

    rows = []
    for name, ids in families.items():
        if len(ids) < MIN_N:
            continue
        native_acc, fame_acc = accuracy(ids, native), accuracy(ids, fame)
        rows.append((name, ids, len(ids), native_acc, fame_acc, fame_acc - native_acc,
                     chance(ids), constant_share(ids)))

    total_native, total_fame = accuracy(qids, native), accuracy(qids, fame)
    fixed = sum(1 for q in qids if fame[q]["correct"] and not native[q]["correct"])
    broken = sum(1 for q in qids if native[q]["correct"] and not fame[q]["correct"])
    both_wrong = sum(1 for q in qids if not native[q]["correct"] and not fame[q]["correct"])

    out = [
        "# Question families: what FAME fixes and what it cannot", "",
        f"Whole set: native {total_native:.2f} -> FAME {total_fame:.2f} "
        f"(delta {total_fame - total_native:+.2f}), n = {len(qids)}.", "",
        f"Item ledger: fixed {fixed}, broken {broken}, still wrong {both_wrong}; "
        f"net {fixed - broken:+d}. {fixed + broken} items change state, so a single example is "
        "illustrative of a family, not evidence on its own.", "",
        f"Families are the first four words of the question; only families with n >= {MIN_N} are "
        "shown. `const` is the share of the family held by its most common gold letter, and "
        "`chance` is the mean 1/(number of options), which varies across MMAU-Pro.", "",
    ]

    wins = sorted([r for r in rows if r[5] >= WIN_MARGIN], key=lambda r: -r[5])
    out += [f"## Families FAME improves by at least {WIN_MARGIN:.0f} points", "",
            "| question family | n | chance | native | FAME | delta | const |",
            "|---|---|---|---|---|---|---|"]
    for name, ids, n, native_acc, fame_acc, delta, ch, const in wins:
        out.append(f"| `{name}...` | {n} | {ch:.1f} | {native_acc:.1f} | {fame_acc:.1f} | "
                   f"**{delta:+.1f}** | {const:.0f}% |")
    out += ["", "### Items FAME answers correctly and the native model does not", ""]
    for name, ids, n, native_acc, fame_acc, delta, ch, const in wins[:8]:
        out += [f"**`{name}...`** (n={n}, {native_acc:.1f} -> {fame_acc:.1f})", ""]
        for question, gold, native_choice, fame_choice in examples(ids, "win"):
            out += [f'* *"{question}"*',
                    f"  gold **{gold}** - native said *{native_choice}* - FAME said **{fame_choice}**"]
        out.append("")

    hard = sorted([r for r in rows if r[3] <= HARD_CEIL and r[4] <= HARD_CEIL], key=lambda r: -r[2])
    out += [f"## Families neither model can solve (both at or below {HARD_CEIL:.0f}%)", "",
            "| question family | n | chance | native | FAME | delta | const |",
            "|---|---|---|---|---|---|---|"]
    for name, ids, n, native_acc, fame_acc, delta, ch, const in hard:
        out.append(f"| `{name}...` | {n} | {ch:.1f} | {native_acc:.1f} | {fame_acc:.1f} | "
                   f"{delta:+.1f} | {const:.0f}% |")
    out += ["", "### Items both models get wrong", ""]
    for name, ids, n, native_acc, fame_acc, delta, ch, const in hard[:8]:
        out += [f"**`{name}...`** (n={n}, native {native_acc:.1f} / FAME {fame_acc:.1f}, "
                f"chance {ch:.1f})", ""]
        for question, gold, native_choice, fame_choice in examples(ids, "hard"):
            out += [f'* *"{question}"*',
                    f"  gold **{gold}** - native said *{native_choice}* - FAME said *{fame_choice}*"]
        out.append("")

    losses = sorted([r for r in rows if r[5] <= -WIN_MARGIN], key=lambda r: r[5])
    out += [f"## Families FAME loses by at least {WIN_MARGIN:.0f} points", "",
            "| question family | n | chance | native | FAME | delta | const |",
            "|---|---|---|---|---|---|---|"]
    for name, ids, n, native_acc, fame_acc, delta, ch, const in losses:
        out.append(f"| `{name}...` | {n} | {ch:.1f} | {native_acc:.1f} | {fame_acc:.1f} | "
                   f"{delta:+.1f} | {const:.0f}% |")
    out += ["", f"({len(wins)} win families, {len(losses)} loss families, {len(hard)} unsolved, "
            f"{len(rows)} families with n >= {MIN_N} in total.)"]

    Path(args.out).write_text("\n".join(out) + "\n")
    print(f"[question-families] wrote {args.out}")
    print(f"  native {total_native:.2f} -> FAME {total_fame:.2f} ({total_fame - total_native:+.2f})")
    print(f"  {len(wins)} win / {len(losses)} loss / {len(hard)} unsolved / {len(rows)} families")


if __name__ == "__main__":
    main()
