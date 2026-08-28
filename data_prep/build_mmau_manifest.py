"""Build the MMAU-Pro evaluation manifest from the released test split.

Keeps the single-audio multiple-choice items whose audio file is present and whose answer
appears among the choices.
"""
import json, os
import pyarrow.parquet as pq

BASE = "data/raw/mmau_pro"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
OUT = "data/benchmarks/mmau_pro/manifest.jsonl"

rows = pq.read_table(f"{BASE}/test.parquet").to_pylist()
out = []
skipped = {"multi_audio": 0, "open_ended": 0, "no_audio_file": 0, "answer_not_in_choices": 0}
for r in rows:
    ap = r.get("audio_path") or []
    ch = r.get("choices") or []
    if len(ap) != 1:
        skipped["multi_audio"] += 1; continue
    if len(ch) < 2:
        skipped["open_ended"] += 1; continue
    full = os.path.join(BASE, ap[0])
    if not os.path.exists(full):
        skipped["no_audio_file"] += 1; continue
    ans = str(r.get("answer", "")).strip()
    # match answer text to a choice
    idx = None
    for i, c in enumerate(ch):
        if str(c).strip() == ans:
            idx = i; break
    if idx is None:
        skipped["answer_not_in_choices"] += 1; continue
    out.append({
        "id": str(r["id"]), "audio_path": full, "dataset": "MMAU-Pro-official",
        "source_dataset": "MMAU-Pro", "expert": "structure", "task_type": "qa",
        "question": str(r.get("question") or "").strip(), "options": [str(c) for c in ch],
        "answer": ch[idx], "answer_letter": LETTERS[idx], "answer_index": idx, "label": idx,
        "sample_rate": 16000, "category": r.get("category"), "length_type": r.get("length_type"),
    })
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    for x in out:
        f.write(json.dumps(x) + "\n")
print(f"wrote {len(out)} official MCQ rows -> {OUT}")
print("skipped:", skipped)
import collections
print("category dist:", dict(collections.Counter(x["category"] for x in out)))
