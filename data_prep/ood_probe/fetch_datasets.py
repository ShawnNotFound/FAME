#!/usr/bin/env python
"""Fetch the four out-of-domain corpora used to test per-expert specialisation.

Each is chosen so its label set is exactly one aspect, and so that it is genuinely out of
domain for the corpus that aspect's expert was trained on:

  event     UrbanSound8K   8,732 clips, 10 classes, 10 author-defined folds. Freesound-derived,
                           as ESC-50 is, so the overlap with the Stage 1 event data is computed
                           rather than assumed -- ESC-50 filenames carry the Freesound clip id
                           and the UrbanSound8K metadata carries `fsID`.
  entity    IRMAS          6,705 excerpts, 11 predominant instruments, polyphonic commercial
                           music. The entity expert was trained on NSynth, i.e. isolated
                           synthesised single notes: same competence, very different audio.
  modifier  CREMA-D        7,442 clips, 91 actors, 6 emotions. Corpus-disjoint from IEMOCAP.
  structure LibriCount     5,720 clips, 11 balanced classes (0-10 concurrent speakers).

There is no comparable corpus for the relation aspect, so it has no matched column.

Set HF_HOME to control where the hub cache lands.
"""
import os, sys, subprocess, zipfile
from pathlib import Path

ROOT = Path("data/ood_probe")
# set HF_HOME to control where downloads are cached
ROOT.mkdir(parents=True, exist_ok=True)


def log(*a):
    print("[fetch]", *a, flush=True)


def hf_snapshot(repo_id, dest):
    from huggingface_hub import snapshot_download
    dest = ROOT / dest
    if (dest / ".complete").exists():
        log("SKIP (already complete)", repo_id)
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(dest),
                      max_workers=4)
    (dest / ".complete").write_text("ok\n")
    log("DONE", repo_id, "->", dest)
    return dest


def zenodo(record, filename, dest):
    """Stream one Zenodo file and unzip it. Zenodo has no auth wall for these records."""
    dest = ROOT / dest
    if (dest / ".complete").exists():
        log("SKIP (already complete)", filename)
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest / filename
    url = f"https://zenodo.org/records/{record}/files/{filename}?download=1"
    if not zpath.exists():
        # -C - resumes a partial file, which matters for a 3 GB pull over a shared link
        rc = subprocess.call(["curl", "-L", "-C", "-", "--retry", "5", "--retry-delay", "10",
                              "-o", str(zpath), url])
        if rc != 0:
            log("CURL FAILED", filename, "rc", rc)
            return None
    log("unzipping", zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(dest)
    zpath.unlink()          # the extracted tree is what we keep; /data2 is tight
    (dest / ".complete").write_text("ok\n")
    log("DONE", filename, "->", dest)
    return dest


if __name__ == "__main__":
    which = sys.argv[1:] or ["cremad", "libricount", "irmas", "urbansound8k"]
    if "cremad" in which:
        hf_snapshot("confit/cremad", "cremad")
    if "libricount" in which:
        for f in (1, 2, 3):
            hf_snapshot(f"DynamicSuperb/HEARSpeakerCountIdentification_LibriCount-Fold{f}",
                        f"libricount/fold{f}")
    if "irmas" in which:
        # TrainingData is the single-label 11-class part; the official TestingData is multi-label
        # polyphonic full excerpts and is the wrong shape for a fixed-label linear probe.
        zenodo(1290750, "IRMAS-TrainingData.zip", "irmas")
    if "urbansound8k" in which:
        hf_snapshot("danavery/urbansound8K", "urbansound8k")
    log("ALL REQUESTED FETCHES FINISHED")
