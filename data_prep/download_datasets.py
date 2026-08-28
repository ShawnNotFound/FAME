"""Download the raw corpora named in the dataset inventory into `data/raw`."""
from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import os
import shutil
import urllib.request
import zipfile
from itertools import islice
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import soundfile as sf
import yaml


DEFAULT_OUTPUT_ROOT = Path("data/raw")
DEFAULT_HF_HOME = None

# DCASE 2016 Task 2 (Synthetic Audio Sound Event Detection).
# Challenge page: https://dcase.community/challenge2016/task-sound-event-detection-in-synthetic-audio
# The archive below is the official *training + development* release (CC-BY 3.0). It contains
#   dcase2016_task2_train/  220 isolated event recordings (11 classes x 20)
#   dcase2016_task2_dev/    18 two-minute synthetic scenes WITH per-event onset/offset annotations
# The separate evaluation ("test") release is deliberately NOT used anywhere in this repository.
DCASE2016_TASK2_TRAIN_DEV_URL = (
    "https://archive.org/download/dcase2016_task2_train_dev/dcase2016_task2_train_dev.zip"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download/export Hugging Face audio datasets for real Stage 1."
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--hf-home", type=Path, default=DEFAULT_HF_HOME)
    parser.add_argument(
        "--inventory",
        type=Path,
        default=Path("configs/dataset_inventory.yaml"),
    )
    parser.add_argument(
        "--datasets",
        default="esc50,audioset,voxceleb,nsynth,dcase_dev,vad,iemocap",
        help=(
            "Comma-separated source keys to export. Use 'dcase_dev' for the official DCASE 2016 "
            "Task 2 development set (real onset/offset annotations). 'dcase_hf_legacy' reproduces "
            "the superseded Dynamic-SUPERB export and is kept only for provenance."
        ),
    )
    parser.add_argument("--audioset-rows", type=int, default=5000)
    parser.add_argument("--iemocap-rows", type=int, default=None)
    parser.add_argument(
        "--dcase-window-seconds",
        type=float,
        default=30.0,
        help=(
            "Window length for slicing the 120 s DCASE dev scenes. The Stage 1 audio front end "
            "crops to 30 s (see data/audio_preprocess.py), so timestamps in a 120 s clip would "
            "refer to audio the model never sees."
        ),
    )
    parser.add_argument("--dcase-window-stride", type=float, default=15.0)
    parser.add_argument(
        "--dcase-archive",
        type=Path,
        default=None,
        help="Optional path to a pre-downloaded dcase2016_task2_train_dev.zip.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("HF_HOME", str(args.hf_home))
    os.environ.setdefault("HF_DATASETS_CACHE", str(args.hf_home / "datasets"))
    args.output_root.mkdir(parents=True, exist_ok=True)
    args.hf_home.mkdir(parents=True, exist_ok=True)

    selected = {item.strip().lower() for item in args.datasets.split(",") if item.strip()}
    summary: dict[str, Any] = {"output_root": str(args.output_root), "sources": {}}

    exporters = {
        "esc50": lambda: export_esc50(args.output_root / "esc50", args.overwrite),
        "audioset": lambda: export_audioset(
            args.output_root / "audioset", args.audioset_rows, args.overwrite
        ),
        "voxceleb": lambda: export_mini_voxceleb(
            args.output_root / "voxceleb_mini", args.overwrite
        ),
        "nsynth": lambda: export_dynamic_superb_classification(
            repo_id="DynamicSuperb/InstrumentClassification_Nsynth",
            split_names=["test"],
            output_dir=args.output_root / "nsynth_instrument",
            metadata_name="metadata.csv",
            label_column="instrument",
            overwrite=args.overwrite,
        ),
        "dcase_dev": lambda: export_dcase2016_task2_dev(
            args.output_root / "dcase2016_task2_dev",
            args.overwrite,
            window_seconds=args.dcase_window_seconds,
            window_stride=args.dcase_window_stride,
            archive_path=args.dcase_archive,
        ),
        "dcase_hf_legacy": lambda: export_dcase_hf_legacy(
            args.output_root / "dcase2016_task2", args.overwrite
        ),
        "vad": lambda: export_vad(args.output_root / "oration_vad", args.overwrite),
        "iemocap": lambda: export_iemocap(
            args.output_root / "iemocap", args.iemocap_rows, args.overwrite
        ),
    }

    for name, exporter in exporters.items():
        if name not in selected:
            continue
        print(f"[download-hf] exporting {name}", flush=True)
        summary["sources"][name] = exporter()
        print(json.dumps(summary["sources"][name], indent=2), flush=True)

    update_inventory(args.inventory, summary)
    summary_path = args.output_root / "download_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps({"summary": str(summary_path), "inventory": str(args.inventory)}, indent=2))


def load_dataset(*args: Any, **kwargs: Any) -> Any:
    from datasets import load_dataset as hf_load_dataset

    return hf_load_dataset(*args, **kwargs)


def export_esc50(output_dir: Path, overwrite: bool) -> dict[str, Any]:
    audio_dir = output_dir / "audio"
    metadata_csv = output_dir / "metadata.csv"
    if metadata_csv.exists() and not overwrite:
        return {"metadata_csv": str(metadata_csv), "audio_dir": str(audio_dir), "rows": count_csv(metadata_csv)}
    ds = load_dataset("renumics/esc50", split="train")
    label_names = ds.features["label"].names
    rows = []
    for index, example in enumerate(ds):
        filename = example.get("src_file") or f"esc50_{index:06d}.wav"
        filename = ensure_wav_name(filename)
        save_audio(example["audio"], audio_dir / filename)
        label_id = int(example["label"])
        rows.append(
            {
                "filename": filename,
                "category": label_names[label_id],
                "target": label_id,
                "fold": example.get("fold"),
            }
        )
    write_csv(metadata_csv, rows, ["filename", "category", "target", "fold"])
    return {"metadata_csv": str(metadata_csv), "audio_dir": str(audio_dir), "rows": len(rows)}


def export_audioset(output_dir: Path, max_rows: int, overwrite: bool) -> dict[str, Any]:
    audio_dir = output_dir / "audio"
    metadata_csv = output_dir / "metadata.csv"
    if metadata_csv.exists() and not overwrite:
        return {"metadata_csv": str(metadata_csv), "audio_root": str(audio_dir), "rows": count_csv(metadata_csv)}
    ds = load_dataset("agkphysics/AudioSet", split="train", streaming=True)
    rows = []
    for index, example in enumerate(islice(ds, max_rows)):
        video_id = str(example.get("video_id") or f"audioset_{index:08d}")
        labels = example.get("human_labels") or example.get("labels") or []
        if isinstance(labels, str):
            labels = [labels]
        if not labels:
            continue
        filename = ensure_wav_name(video_id)
        save_audio(example["audio"], audio_dir / filename)
        rows.append(
            {
                "YTID": video_id,
                "positive_labels": ",".join(str(label) for label in labels),
                "audio_path": filename,
            }
        )
    write_csv(metadata_csv, rows, ["YTID", "positive_labels", "audio_path"])
    return {"metadata_csv": str(metadata_csv), "audio_root": str(audio_dir), "rows": len(rows)}


def export_mini_voxceleb(output_dir: Path, overwrite: bool) -> dict[str, Any]:
    root = output_dir / "audio"
    marker = output_dir / "metadata.json"
    if marker.exists() and not overwrite:
        with marker.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        payload["root"] = str(root)
        return payload
    rows = 0
    speakers: set[str] = set()
    for split in ["train", "validation", "test"]:
        ds = load_dataset("s3prl/mini_voxceleb1", split=split)
        for index, example in enumerate(ds):
            audio = example["audio"]
            speaker = speaker_from_vox_path(audio.get("path"), example.get("label"))
            speakers.add(speaker)
            filename = f"{split}_{index:06d}_{Path(str(audio.get('path') or '')).name or 'clip.wav'}"
            filename = ensure_wav_name(filename)
            save_audio(audio, root / speaker / filename)
            rows += 1
    payload = {"root": str(root), "rows": rows, "speakers": len(speakers)}
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def export_dynamic_superb_classification(
    repo_id: str,
    split_names: list[str],
    output_dir: Path,
    metadata_name: str,
    label_column: str,
    overwrite: bool,
) -> dict[str, Any]:
    audio_dir = output_dir / "audio"
    metadata_csv = output_dir / metadata_name
    if metadata_csv.exists() and not overwrite:
        return {"metadata_csv": str(metadata_csv), "audio_root": str(audio_dir), "rows": count_csv(metadata_csv)}
    rows = []
    for split in split_names:
        ds = load_dataset(repo_id, split=split)
        for index, example in enumerate(ds):
            clip_id = str(example.get("file") or f"{split}_{index:06d}")
            filename = ensure_wav_name(f"{split}_{clip_id}")
            save_audio(example["audio"], audio_dir / filename)
            rows.append(
                {
                    "id": f"{split}_{clip_id}",
                    "audio_path": filename,
                    label_column: str(example["label"]),
                }
            )
    write_csv(metadata_csv, rows, ["id", "audio_path", label_column])
    return {"metadata_csv": str(metadata_csv), "audio_root": str(audio_dir), "rows": len(rows)}


def export_dcase2016_task2_dev(
    output_dir: Path,
    overwrite: bool,
    window_seconds: float = 30.0,
    window_stride: float = 15.0,
    target_sample_rate: int = 16000,
    min_event_coverage: float = 0.5,
    archive_url: str = DCASE2016_TASK2_TRAIN_DEV_URL,
    archive_path: Path | None = None,
) -> dict[str, Any]:
    """Export the official DCASE 2016 Task 2 *development* set with real event boundaries.

    The development release is the correct split to build training data from: it ships 18
    two-minute synthetic office scenes together with tab-separated ``onset<TAB>offset<TAB>label``
    annotations for every event. The challenge's separate evaluation release is not downloaded.

    Two things happen here that are worth stating explicitly, because both were wrong in the
    superseded export (see ``export_dcase_hf_legacy``):

    1. Onsets and offsets are carried through verbatim. Events last ~0.2-3.3 s inside a 120 s
       scene, so temporal questions built from them are actually about the audio.
    2. The 120 s scenes are sliced into ``window_seconds`` windows and timestamps are rewritten
       relative to each window. Stage 1's front end crops every input to 30 s
       (``AudioPreprocessConfig.max_duration_seconds``), so an un-windowed 120 s clip would pair a
       question about t=94 s with audio the model never receives.

    Both the untouched source scenes (``source/``, ``events_source.tsv``) and the derived windows
    (``audio/``, ``events.tsv``) are written, so the derivation is auditable.
    """
    audio_dir = output_dir / "audio"
    metadata_tsv = output_dir / "events.tsv"
    windows_tsv = output_dir / "windows.tsv"
    source_dir = output_dir / "source"
    source_tsv = output_dir / "events_source.tsv"
    if metadata_tsv.exists() and not overwrite:
        return {
            "metadata": str(metadata_tsv),
            "audio_root": str(audio_dir),
            "rows": count_csv(metadata_tsv, delimiter="\t"),
            "windows": count_csv(windows_tsv, delimiter="\t") if windows_tsv.exists() else None,
        }

    root = fetch_dcase2016_task2_train_dev(output_dir, archive_url, archive_path)
    dev_root = root / "dcase2016_task2_dev"
    sound_dir = dev_root / "sound"
    annotation_dir = dev_root / "annotation"
    if not sound_dir.is_dir() or not annotation_dir.is_dir():
        raise RuntimeError(f"Unexpected DCASE archive layout under {root}")

    source_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)
    source_rows: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []

    for wav_path in sorted(sound_dir.glob("*.wav")):
        stem = wav_path.stem
        annotation_path = annotation_dir / f"{stem}.txt"
        if not annotation_path.exists():
            print(f"[download-hf] WARNING no annotation for {stem}, skipping", flush=True)
            continue
        events = read_dcase_annotation(annotation_path)
        shutil.copy2(wav_path, source_dir / wav_path.name)
        shutil.copy2(annotation_path, source_dir / annotation_path.name)
        for onset, offset, label in events:
            source_rows.append(
                {"filename": wav_path.name, "onset": round(onset, 3), "offset": round(offset, 3), "event_label": label}
            )

        waveform, sample_rate = sf.read(str(wav_path), dtype="float32", always_2d=False)
        waveform = mono(waveform)
        waveform, sample_rate = resample_mono(waveform, sample_rate, target_sample_rate)
        duration = float(waveform.shape[0]) / float(sample_rate)
        for window_index, start in enumerate(window_starts(duration, window_seconds, window_stride)):
            end = min(duration, start + window_seconds)
            window_name = f"{stem}__w{window_index:02d}.wav"
            begin_sample = int(round(start * sample_rate))
            end_sample = int(round(end * sample_rate))
            sf.write(audio_dir / window_name, waveform[begin_sample:end_sample], sample_rate)
            kept = 0
            for onset, offset, label in events:
                overlap = min(offset, end) - max(onset, start)
                span = max(offset - onset, 1e-6)
                if overlap <= 0 or overlap / span < min_event_coverage:
                    continue
                kept += 1
                event_rows.append(
                    {
                        "filename": window_name,
                        "onset": round(max(onset, start) - start, 3),
                        "offset": round(min(offset, end) - start, 3),
                        "event_label": label,
                        "group": stem,
                    }
                )
            window_rows.append(
                {
                    "filename": window_name,
                    "source_clip": wav_path.name,
                    "group": stem,
                    "window_start": round(start, 3),
                    "window_end": round(end, 3),
                    "num_events": kept,
                }
            )

    write_csv(source_tsv, source_rows, ["filename", "onset", "offset", "event_label"], delimiter="\t")
    write_csv(windows_tsv, window_rows, ["filename", "source_clip", "group", "window_start", "window_end", "num_events"], delimiter="\t")
    write_csv(metadata_tsv, event_rows, ["filename", "onset", "offset", "event_label", "group"], delimiter="\t")
    return {
        "metadata": str(metadata_tsv),
        "audio_root": str(audio_dir),
        "rows": len(event_rows),
        "windows": len(window_rows),
        "source_clips": len({row["filename"] for row in source_rows}),
        "source_events": len(source_rows),
        "window_seconds": window_seconds,
        "window_stride": window_stride,
        "sample_rate": target_sample_rate,
        "split": "development",
        "license": "CC-BY 3.0",
        "url": archive_url,
    }


def fetch_dcase2016_task2_train_dev(
    output_dir: Path, archive_url: str, archive_path: Path | None
) -> Path:
    """Download (once) and unpack the train+dev archive; return the extracted root."""
    archive_dir = output_dir / "_archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    zip_path = Path(archive_path) if archive_path else archive_dir / "dcase2016_task2_train_dev.zip"
    if not zip_path.exists():
        print(f"[download-hf] downloading {archive_url}", flush=True)
        tmp_path = zip_path.with_suffix(".zip.part")
        with urllib.request.urlopen(archive_url) as response, tmp_path.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        tmp_path.replace(zip_path)
    extract_dir = archive_dir / "extracted"
    root = extract_dir / "dcase2016_task2_train_dev"
    if not root.is_dir():
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(extract_dir)
    if not root.is_dir():
        candidates = [path for path in extract_dir.glob("*") if path.is_dir()]
        if len(candidates) != 1:
            raise RuntimeError(f"Could not locate the DCASE root inside {extract_dir}")
        root = candidates[0]
    return root


def read_dcase_annotation(path: Path) -> list[tuple[float, float, str]]:
    events: list[tuple[float, float, str]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            onset = float(parts[0])
            offset = float(parts[1])
        except ValueError:
            continue
        events.append((onset, max(onset, offset), parts[2]))
    return sorted(events)


def window_starts(duration: float, window_seconds: float, stride: float) -> list[float]:
    if duration <= window_seconds or window_seconds <= 0:
        return [0.0]
    stride = stride if stride > 0 else window_seconds
    starts: list[float] = []
    start = 0.0
    while start + window_seconds <= duration + 1e-6:
        starts.append(round(start, 3))
        start += stride
    if starts and starts[-1] + window_seconds < duration - 1e-6:
        starts.append(round(duration - window_seconds, 3))
    return starts


def mono(waveform: np.ndarray) -> np.ndarray:
    if waveform.ndim == 1:
        return waveform
    axis = 1 if waveform.shape[1] <= waveform.shape[0] else 0
    return waveform.mean(axis=axis)


def resample_mono(waveform: np.ndarray, sample_rate: int, target_sample_rate: int) -> tuple[np.ndarray, int]:
    if target_sample_rate <= 0 or sample_rate == target_sample_rate:
        return waveform, int(sample_rate)
    try:
        from math import gcd

        from scipy.signal import resample_poly

        divisor = gcd(int(sample_rate), int(target_sample_rate))
        resampled = resample_poly(waveform, int(target_sample_rate) // divisor, int(sample_rate) // divisor)
        return np.asarray(resampled, dtype="float32"), int(target_sample_rate)
    except Exception as error:  # pragma: no cover - depends on optional scipy
        print(f"[download-hf] WARNING resample unavailable ({error}); keeping {sample_rate} Hz", flush=True)
        return waveform, int(sample_rate)


def export_dcase_hf_legacy(output_dir: Path, overwrite: bool) -> dict[str, Any]:
    """SUPERSEDED. Kept only so the earlier export is reproducible and auditable.

    Two defects, both fixed by ``export_dcase2016_task2_dev``:

    * it reads the ``test`` split of a third-party repackaging rather than the challenge's
      development set, and
    * the repackaging carries only clip-level labels, so every event is written as
      ``onset=0.0, offset=duration``. Any "which time range contains X?" question built on top of
      it is then answered by naming the whole clip, with no reference to the audio.

    Do not use this for new data. It is not referenced by the default ``--datasets`` list.
    """
    audio_dir = output_dir / "audio"
    metadata_tsv = output_dir / "events.tsv"
    if metadata_tsv.exists() and not overwrite:
        return {"metadata": str(metadata_tsv), "audio_root": str(audio_dir), "rows": count_csv(metadata_tsv, delimiter="\t")}
    rows = []
    ds = load_dataset("DynamicSuperb/HEARSoundEventDetection_DCASE2016Task2", split="test")
    for index, example in enumerate(ds):
        clip_id = str(example.get("file") or f"dcase_{index:06d}")
        filename = ensure_wav_name(clip_id)
        audio_info = save_audio(example["audio"], audio_dir / filename)
        duration = audio_info["duration"]
        labels = parse_label_list(example.get("label"))
        if not labels:
            labels = ["event"]
        for label in labels:
            rows.append(
                {
                    "filename": filename,
                    "onset": 0.0,
                    "offset": duration,
                    "event_label": label,
                }
            )
    write_csv(metadata_tsv, rows, ["filename", "onset", "offset", "event_label"], delimiter="\t")
    return {"metadata": str(metadata_tsv), "audio_root": str(audio_dir), "rows": len(rows)}


def export_vad(output_dir: Path, overwrite: bool) -> dict[str, Any]:
    audio_dir = output_dir / "audio"
    metadata_tsv = output_dir / "vad.tsv"
    if metadata_tsv.exists() and not overwrite:
        return {"metadata": str(metadata_tsv), "audio_root": str(audio_dir), "rows": count_csv(metadata_tsv, delimiter="\t")}
    rows = []
    for split in ["train", "validation", "test"]:
        ds = load_dataset("Oration/voice-activity-detection", split=split, streaming=True)
        for index, example in enumerate(ds):
            clip_id = str(example.get("file_name") or example.get("original_filename") or f"{split}_{index:06d}")
            filename = ensure_wav_name(f"{split}_{clip_id}")
            save_audio(example["audio"], audio_dir / filename)
            intervals = normalize_intervals(example.get("intervals"))
            if not intervals:
                intervals = [{"start": 0.0, "end": 0.0, "label": "speech"}]
            for interval in intervals:
                rows.append(
                    {
                        "filename": filename,
                        "onset": interval["start"],
                        "offset": interval["end"],
                        "label": interval["label"],
                    }
                )
    write_csv(metadata_tsv, rows, ["filename", "onset", "offset", "label"], delimiter="\t")
    return {"metadata": str(metadata_tsv), "audio_root": str(audio_dir), "rows": len(rows)}


def export_iemocap(output_dir: Path, max_rows: int | None, overwrite: bool) -> dict[str, Any]:
    audio_dir = output_dir / "audio"
    metadata_csv = output_dir / "metadata.csv"
    if metadata_csv.exists() and not overwrite:
        return {"metadata_csv": str(metadata_csv), "audio_root": str(audio_dir), "rows": count_csv(metadata_csv)}
    ds = load_dataset("AbstractTTS/IEMOCAP", split="train")
    iterator: Iterable[dict[str, Any]] = ds if max_rows is None else islice(ds, max_rows)
    rows = []
    for index, example in enumerate(iterator):
        clip_id = str(example.get("file") or f"iemocap_{index:06d}")
        filename = ensure_wav_name(clip_id)
        save_audio(example["audio"], audio_dir / filename)
        rows.append(
            {
                "id": Path(filename).stem,
                "audio_path": filename,
                "emotion": str(example.get("major_emotion") or "unknown"),
            }
        )
    write_csv(metadata_csv, rows, ["id", "audio_path", "emotion"])
    return {"metadata_csv": str(metadata_csv), "audio_root": str(audio_dir), "rows": len(rows)}


def save_audio(audio: dict[str, Any], output_path: Path) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    array: np.ndarray | None = None
    sample_rate: int | None = None
    if isinstance(audio, dict):
        if audio.get("array") is not None:
            array = np.asarray(audio["array"], dtype="float32")
            sample_rate = int(audio.get("sampling_rate") or 16000)
        elif audio.get("bytes") is not None:
            with sf.SoundFile(io.BytesIO(audio["bytes"])) as handle:
                array = handle.read(dtype="float32", always_2d=False)
                sample_rate = int(handle.samplerate)
        elif audio.get("path"):
            array, sample_rate = sf.read(str(audio["path"]), dtype="float32", always_2d=False)
            sample_rate = int(sample_rate)
    if array is None or sample_rate is None:
        raise ValueError(f"Could not decode audio for {output_path}")
    if array.ndim == 2 and array.shape[0] <= 8 and array.shape[1] > array.shape[0]:
        array = array.T
    sf.write(output_path, array, sample_rate)
    duration = float(array.shape[0]) / float(sample_rate) if array.ndim else 0.0
    return {"path": str(output_path), "sample_rate": sample_rate, "duration": duration}


def ensure_wav_name(value: str) -> str:
    path = Path(value)
    stem = sanitize(path.stem if path.suffix else value)
    return f"{stem}.wav"


def sanitize(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"_", "-", "."} else "_" for ch in value)


def speaker_from_vox_path(path: str | None, label: Any) -> str:
    if label not in (None, ""):
        return sanitize(str(label))
    name = Path(str(path or "unknown")).name
    first = name.split("-")[0]
    if first.startswith("id"):
        return sanitize(first)
    parts = Path(str(path or "")).parts
    for part in parts:
        if part.startswith("id"):
            return sanitize(part)
    return "unknown_speaker"


def parse_label_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    text = str(value)
    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        parsed = text
    if isinstance(parsed, list):
        return [str(item) for item in parsed]
    return [item.strip() for item in text.split(",") if item.strip()]


def normalize_intervals(value: Any) -> list[dict[str, Any]]:
    if not value:
        return []
    if isinstance(value, dict):
        starts = value.get("start") or []
        ends = value.get("end") or []
        labels = value.get("label") or []
        return [
            {"start": float(start), "end": float(end), "label": vad_label(label)}
            for start, end, label in zip(starts, ends, labels)
        ]
    if isinstance(value, list):
        return [
            {
                "start": float(item.get("start", 0.0)),
                "end": float(item.get("end", 0.0)),
                "label": vad_label(item.get("label", "speech")),
            }
            for item in value
        ]
    return []


def vad_label(value: Any) -> str:
    if value in (1, "1", True, "speech", "voice"):
        return "speech"
    return str(value)


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
    delimiter: str = ",",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def count_csv(path: Path, delimiter: str = ",") -> int:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return max(0, sum(1 for _ in csv.DictReader(handle, delimiter=delimiter)))


def update_inventory(path: Path, summary: dict[str, Any]) -> None:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        inventory = yaml.safe_load(handle) or {}
    sources = inventory.setdefault("sources", {})
    source_map = summary.get("sources", {})
    if "esc50" in source_map:
        sources.setdefault("esc50", {}).update(
            {
                "enabled": True,
                "metadata_csv": source_map["esc50"]["metadata_csv"],
                "audio_dir": source_map["esc50"]["audio_dir"],
            }
        )
    if "audioset" in source_map:
        sources.setdefault("audioset", {}).update(
            {
                "enabled": True,
                "metadata_csv": source_map["audioset"]["metadata_csv"],
                "audio_root": source_map["audioset"]["audio_root"],
                "path_column": "audio_path",
                "max_rows": None,
            }
        )
    if "voxceleb" in source_map:
        sources.setdefault("voxceleb", {}).update(
            {"enabled": True, "dataset_name": "MiniVoxCeleb1", "root": source_map["voxceleb"]["root"]}
        )
    if "nsynth" in source_map:
        sources.setdefault("mir", {}).update(
            {
                "enabled": True,
                "dataset_name": "NSynthInstrument",
                "metadata_csv": source_map["nsynth"]["metadata_csv"],
                "audio_root": source_map["nsynth"]["audio_root"],
                "path_column": "audio_path",
                "instrument_column": "instrument",
            }
        )
    if "dcase_dev" in source_map:
        sources.setdefault("dcase_dev", {}).update(
            {
                "enabled": True,
                "dataset_name": "DCASE2016Task2Dev",
                "split": "development",
                "metadata": source_map["dcase_dev"]["metadata"],
                "audio_root": source_map["dcase_dev"]["audio_root"],
                "delimiter": "\t",
                "filename_column": "filename",
                "onset_column": "onset",
                "offset_column": "offset",
                "label_column": "event_label",
                "group_column": "group",
            }
        )
        # The old test-split export must not be picked up alongside the dev one.
        if "dcase" in sources:
            sources["dcase"]["enabled"] = False
            sources["dcase"]["note"] = (
                "SUPERSEDED by dcase_dev. Test split of a third-party repackaging with "
                "onset/offset flattened to the whole clip. Retained for provenance only."
            )
    if "dcase_hf_legacy" in source_map:
        sources.setdefault("dcase", {}).update(
            {
                "enabled": False,
                "dataset_name": "DCASE2016Task2",
                "metadata": source_map["dcase_hf_legacy"]["metadata"],
                "audio_root": source_map["dcase_hf_legacy"]["audio_root"],
                "delimiter": "\t",
            }
        )
    if "vad" in source_map:
        sources.setdefault("vad", {}).update(
            {
                "enabled": True,
                "dataset_name": "OrationVAD",
                "metadata": source_map["vad"]["metadata"],
                "audio_root": source_map["vad"]["audio_root"],
                "delimiter": "\t",
            }
        )
    if "iemocap" in source_map:
        sources.setdefault("iemocap", {}).update(
            {
                "enabled": True,
                "metadata_csv": source_map["iemocap"]["metadata_csv"],
                "audio_root": source_map["iemocap"]["audio_root"],
                "path_column": "audio_path",
                "emotion_column": "emotion",
            }
        )
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(inventory, handle, sort_keys=False, allow_unicode=True)


if __name__ == "__main__":
    main()
