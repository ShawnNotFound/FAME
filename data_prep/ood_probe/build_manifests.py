#!/usr/bin/env python
"""Build the out-of-domain probe manifests, one per aspect competence.

Splits are chosen so the probe cannot win by memorising a nuisance identity:

  UrbanSound8K  the official 10 folds (1-8 / 9 / 10), minus the clips whose Freesound source
                recording also appears in the Stage 1 ESC-50 rows;
  IRMAS         split by source track id parsed from the filename, so no two excerpts of one
                song land on opposite sides -- a random split would make every column look
                better without changing what is measured;
  CREMA-D       split by actor id, the standard speaker-independent protocol;
  LibriCount    stratified random over the 11 counts, seeded, since the corpus ships one pool.
"""
import json, re, random, collections, io
from pathlib import Path

ROOT = Path("data/ood_probe")
OUT = ROOT / "manifests"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 1234


def write(name, rows):
    p = OUT / f"{name}.jsonl"
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    c = collections.Counter(r["split"] for r in rows)
    lab = collections.Counter(r["label"] for r in rows)
    print(f"[manifest] {name}: n={len(rows)} splits={dict(c)} classes={len(lab)} "
          f"min/max per class={min(lab.values())}/{max(lab.values())}")
    return p


# ---------------------------------------------------------------- event : UrbanSound8K
def urbansound8k():
    import pyarrow.parquet as pq, glob, soundfile as sf
    block = set(json.load(open(ROOT / "us8k_blocklist.json")))
    wavdir = ROOT / "urbansound8k" / "wav"
    wavdir.mkdir(exist_ok=True)
    rows, dropped = [], 0
    for f in sorted(glob.glob(str(ROOT / "urbansound8k/data/*.parquet"))):
        t = pq.read_table(f)
        for r in t.to_pylist():
            if r["slice_file_name"] in block:
                dropped += 1
                continue
            dest = wavdir / r["slice_file_name"]
            if not dest.exists():                       # materialise once; parquet audio is bytes
                data, sr = sf.read(io.BytesIO(r["audio"]["bytes"]))
                sf.write(dest, data, sr)
            fold = int(r["fold"])
            rows.append({"audio_path": str(dest), "label": r["class"],
                         "split": "train" if fold <= 8 else ("val" if fold == 9 else "test"),
                         "group": f"fold{fold}"})
    print(f"[manifest] urbansound8k dropped {dropped} ESC-50-contaminated clips")
    return write("event_urbansound8k", rows)


# ---------------------------------------------------------------- entity : IRMAS
IRMAS_TRACK = re.compile(r"\](\d+)__")


def irmas():
    rows = []
    base = ROOT / "irmas" / "IRMAS-TrainingData"
    tracks = collections.defaultdict(list)
    for p in sorted(base.glob("*/*.wav")):
        m = IRMAS_TRACK.search(p.name)
        # a handful of names do not carry the id; fall back to the whole stem so those clips
        # form their own singleton group rather than silently joining group None
        tid = m.group(1) if m else p.stem
        tracks[(p.parent.name, tid)].append(p)
    rng = random.Random(SEED)
    for (inst, tid), paths in sorted(tracks.items()):
        u = rng.random()
        split = "train" if u < 0.7 else ("val" if u < 0.8 else "test")
        for p in paths:
            rows.append({"audio_path": str(p), "label": inst, "split": split,
                         "group": f"{inst}:{tid}"})
    return write("entity_irmas", rows)


# ---------------------------------------------------------------- modifier : CREMA-D
def cremad():
    rows = []
    paths = sorted((ROOT / "cremad" / "AudioWAV").glob("*.wav"))
    actors = sorted({p.name.split("_")[0] for p in paths})
    rng = random.Random(SEED)
    rng.shuffle(actors)
    n = len(actors)
    tr, va = set(actors[: int(0.7 * n)]), set(actors[int(0.7 * n): int(0.8 * n)])
    for p in paths:
        a, _, emo, _ = p.stem.split("_")
        rows.append({"audio_path": str(p), "label": emo,
                     "split": "train" if a in tr else ("val" if a in va else "test"),
                     "group": a})
    return write("modifier_cremad", rows)


# ---------------------------------------------------------------- structure : LibriCount
def libricount():
    rows = []
    paths = sorted((ROOT / "libricount" / "test").glob("*.wav"))
    rng = random.Random(SEED)
    by = collections.defaultdict(list)
    for p in paths:
        by[p.name.split("_")[0]].append(p)
    for lab, ps in sorted(by.items()):
        ps = sorted(ps)
        rng.shuffle(ps)
        n = len(ps)
        for i, p in enumerate(ps):
            split = "train" if i < 0.7 * n else ("val" if i < 0.8 * n else "test")
            rows.append({"audio_path": str(p), "label": lab, "split": split, "group": p.stem})
    return write("structure_libricount", rows)


if __name__ == "__main__":
    cremad()
    libricount()
    irmas()
    urbansound8k()
