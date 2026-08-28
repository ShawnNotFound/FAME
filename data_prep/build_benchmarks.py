"""Build the MuChoMusic and Clotho-AQA evaluation manifests.

Both releases embed audio bytes in parquet, so the audio is extracted alongside the manifest.
Clotho-AQA is reduced to its yes/no subset, which is the part that admits a clean forced
choice; its open-ended answers are dropped.
"""
from __future__ import annotations
import json, re
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

OUT = Path("data/benchmarks")
LETTERS = "ABCDEFGHIJ"


def audio_ext(b: bytes) -> str:
    if b[:4] == b"RIFF": return "wav"
    if b[:4] == b"fLaC": return "flac"
    if b[:3] == b"ID3" or b[:2] == b"\xff\xfb": return "mp3"
    if b[:4] == b"OggS": return "ogg"
    return "wav"


def write_audio(b: bytes, adir: Path, rid: str) -> str:
    adir.mkdir(parents=True, exist_ok=True)
    p = adir / f"{rid}.{audio_ext(b)}"
    if not p.exists():
        p.write_bytes(b)
    return str(p)


def shards(repo: str, n: int) -> list[str]:
    return [f"data/test-{i:05d}-of-{n:05d}.parquet" for i in range(n)]


def build_muchomusic() -> None:
    name = "mucho_music"; adir = OUT / name / "audio"
    rows = []
    for sh in shards("lmms-lab/muchomusic", 4):
        fp = hf_hub_download("lmms-lab/muchomusic", sh, repo_type="dataset")
        for i, r in enumerate(pq.read_table(fp).to_pylist()):
            # choices "(A) X (B) Y (C) Z (D) W" -> dict; answer "(A) X"
            parts = re.split(r"\((" + "|".join(LETTERS) + r")\)\s*", r["choices"])
            # parts like ['', 'A', 'Reggae ', 'B', 'Pop music ', ...]
            opts = {}
            for j in range(1, len(parts) - 1, 2):
                opts[parts[j]] = parts[j + 1].strip()
            letters = sorted(opts)
            options = [opts[l] for l in letters]
            am = re.match(r"\((" + "|".join(LETTERS) + r")\)", str(r["answer"]).strip())
            if not am or len(options) < 2:
                continue
            ai = letters.index(am.group(1))
            rid = f"mucho_{len(rows)}"
            ap = write_audio(r["context"]["bytes"], adir, rid)
            rows.append({
                "id": rid, "audio_path": ap, "dataset": "MuChoMusic", "source_dataset": "MuChoMusic",
                "expert": "structure", "task_type": "qa",
                "question": str(r["instruction"]).strip(), "options": options,
                "answer": options[ai], "answer_letter": LETTERS[ai], "answer_index": ai,
                "label": ai, "sample_rate": 16000, "category": "music",
            })
    mp = OUT / name / "manifest.jsonl"
    mp.write_text("".join(json.dumps(x) + "\n" for x in rows))
    print(f"[muchomusic] {len(rows)} rows -> {mp}")


def build_clotho() -> None:
    name = "clotho_aqa"; adir = OUT / name / "audio"
    rows = []
    for sh in shards("AudioLLMs/clotho_aqa_test", 3):
        fp = hf_hub_download("AudioLLMs/clotho_aqa_test", sh, repo_type="dataset")
        for r in pq.read_table(fp).to_pylist():
            a = str(r["answer"]).strip().lower()
            if a.startswith("yes"):
                ai = 0
            elif a.startswith("no"):
                ai = 1
            else:
                continue  # drop open-ended (no clean forced choice)
            rid = f"clotho_{len(rows)}"
            ap = write_audio(r["context"]["bytes"], adir, rid)
            rows.append({
                "id": rid, "audio_path": ap, "dataset": "Clotho-AQA", "source_dataset": "Clotho-AQA",
                "expert": "structure", "task_type": "qa",
                "question": str(r["instruction"]).strip(), "options": ["Yes", "No"],
                "answer": ["Yes", "No"][ai], "answer_letter": "AB"[ai], "answer_index": ai,
                "label": ai, "sample_rate": 16000, "category": "audio_qa",
            })
    mp = OUT / name / "manifest.jsonl"
    mp.write_text("".join(json.dumps(x) + "\n" for x in rows))
    print(f"[clotho_aqa] {len(rows)} rows -> {mp}")


if __name__ == "__main__":
    build_muchomusic()
    build_clotho()
