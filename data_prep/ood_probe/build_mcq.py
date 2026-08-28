"""Turn the four out-of-domain corpora into forced-choice manifests.

Each corpus's label set is exactly one aspect, so forcing the routing one-hot onto each expert
in turn asks whether the expert trained for that aspect is the one that performs best on it.

The distractors come from the corpus's own label set, so a question can only be answered from
the audio and not from which options are plausible together.

The design is aspect-matched by construction:

    UrbanSound8K  what sound is present         event
    IRMAS         which instrument is playing   entity
    LibriCount    how many speakers             structure
    CREMA-D       what emotion is expressed     modifier

There is no public fixed-label temporal-relation corpus that is both well known and out of
domain here, so `relation` has no matched column; it is still run on all four corpora as an
off-diagonal control.

Construction rules, fixed before any number was seen:

  * test split only;
  * four options -- the gold label plus three distractors from the corpus's other labels, seeded
    per item so every forced-expert arm sees the identical question, options and option order,
    which makes the arms comparable item by item;
  * the gold letter is placed by a per-item hash rather than always first, and the resulting
    letter histogram is reported so a constant-answer arm is visible.
"""
from __future__ import annotations
import json, random, collections, hashlib
from pathlib import Path

ROOT = Path("data/ood_probe")
MAN = ROOT / "manifests"
OUT = ROOT / "manifests_mcq"
LETTERS = "ABCD"
N_OPT = 4
SEED = 20260818

# corpus -> (question, matched expert, pretty label map or None for identity)
SPECS = {
    "event_urbansound8k": ("Which sound is present in this audio?", "event"),
    "entity_irmas": ("Which musical instrument is playing in this audio?", "entity"),
    "structure_libricount": ("How many people are speaking in this audio?", "structure"),
    "modifier_cremad": ("What emotion is expressed by the speaker in this audio?", "modifier"),
}

# Raw corpus labels are codes (`cel`, `ANG`) or bare integers, which would be unreadable as MCQ
# options and would handicap every arm's language model rather than test its audio. These are the
# corpora's own published expansions, applied identically to all arms, so they change the task's
# difficulty but cannot tilt one arm against another.
IRMAS = {"cel": "cello", "cla": "clarinet", "flu": "flute", "gac": "acoustic guitar",
         "gel": "electric guitar", "org": "organ", "pia": "piano", "sax": "saxophone",
         "tru": "trumpet", "vio": "violin", "voi": "human singing voice"}
CREMAD = {"ANG": "angry", "DIS": "disgust", "FEA": "fear",
          "HAP": "happy", "NEU": "neutral", "SAD": "sad"}


def pretty(stem: str, lab: str) -> str:
    if stem == "entity_irmas":
        return IRMAS[lab]
    if stem == "modifier_cremad":
        return CREMAD[lab]
    if stem == "structure_libricount":
        # 0 IS a class in LibriCount (silence / no talker), so it needs its own phrasing rather
        # than falling through to the ungrammatical "0 speakers"
        return {"0": "no one is speaking", "1": "one speaker"}.get(lab, f"{lab} speakers")
    return lab.replace("_", " ")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for stem, (question, matched) in SPECS.items():
        src = MAN / f"{stem}.jsonl"
        if not src.exists():
            print(f"[mcq] SKIP {stem} (no manifest at {src})")
            continue
        rows = [json.loads(l) for l in open(src)]
        test = [r for r in rows if r["split"] == "test"]
        labels = sorted({r["label"] for r in rows})
        if len(labels) < N_OPT:
            print(f"[mcq] SKIP {stem}: only {len(labels)} labels, need >= {N_OPT}")
            continue

        out_rows, letter_hist, gold_hist = [], collections.Counter(), collections.Counter()
        for i, r in enumerate(test):
            # per-item deterministic RNG: the arms differ only in --force-expert, never in the item
            h = int(hashlib.sha1(f"{SEED}:{r['audio_path']}".encode()).hexdigest()[:12], 16)
            rng = random.Random(h)
            distract = rng.sample([l for l in labels if l != r["label"]], N_OPT - 1)
            slot = h % N_OPT
            opts = distract[:slot] + [r["label"]] + distract[slot:]
            out_rows.append({
                # the key must be `id`: the evaluator dumps {"qid": row["id"]},
                # so a manifest that only carries `qid` dumps a null key for every row and the
                # per-item pairing silently collapses to a single entry
                "id": f"{stem}_{i:05d}",
                "audio_path": r["audio_path"],
                "question": question,
                "options": [pretty(stem, o) for o in opts],
                "answer_letter": LETTERS[slot],
                "category": stem,
                "gold_label": r["label"],
                "matched_expert": matched,
            })
            letter_hist[LETTERS[slot]] += 1
            gold_hist[r["label"]] += 1

        dst = OUT / f"{stem}_mcq.jsonl"
        with open(dst, "w") as f:
            for r in out_rows:
                f.write(json.dumps(r) + "\n")
        n = len(out_rows)
        top = max(letter_hist.values()) / n * 100
        print(f"[mcq] {stem:24s} n={n:5d}  matched={matched:9s}  "
              f"letters={dict(sorted(letter_hist.items()))}  "
              f"most-frequent-letter baseline {top:.2f}%  ({len(gold_hist)} gold classes)")
        print(f"       -> {dst}")


if __name__ == "__main__":
    main()
