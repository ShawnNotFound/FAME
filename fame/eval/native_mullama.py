"""Forced-choice scorer for MU-LLaMA (MERT-330M plus a bespoke LLaMA-7B adapter stack).

Separate from `native_ltu.py` because MU-LLaMA is not a transformers model at all: it ships its
own LLaMA implementation in pure torch plus MERT for audio, loaded through
`llama.load(ckpt, llama_dir, mert_path=..., knn=False)`. There is no fork to isolate and no
`LlamaForCausalLM` to call; scoring goes through `forward_audio` + `forward_inference`, the same
path its own `generate()` uses. `knn=False` is the upstream default, so the retrieval index is
not needed.

`--probe N` free-generates N items before the sweep. A one-letter answer distribution is far more
often a harness fault than a model property, and free generation is what tells the two apart; it
runs in the same process because loading this model twice is expensive.

`llama.format_prompt()` is used verbatim from the repo, including its bug: it interpolates the
builtin `input` into the template, so every prompt literally contains "<built-in function
input>". That is what the deployed demo serves, so reproducing it is the faithful choice.
"""
from __future__ import annotations
import argparse, json, os, sys

import torch

LETTERS = [chr(65 + i) for i in range(26)]


def build_instruction(row) -> str:
    opts = row.get("options") or []
    lines = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
    return f"{row.get('question','').strip()}\n{lines}\nAnswer with the single letter of the correct option."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--llama-dir", required=True)
    ap.add_argument("--mert", default="m-a-p/MERT-v1-330M")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default="mu_llama")
    ap.add_argument("--probe", type=int, default=0, help="free-generate this many items first")
    a = ap.parse_args()

    # torch 2.6 flipped torch.load's default to weights_only=True. MU-LLaMA's checkpoint stores its
    # training argparse.Namespace alongside the tensors, which the restricted unpickler rejects:
    #     UnpicklingError: Unsupported global: GLOBAL argparse.Namespace
    # These are local files we downloaded ourselves from the official repo, so opting this process
    # back into the full unpickler is safe here -- but it is scoped to THIS script rather than set
    # globally, because weights_only=True is the right default for anything not hand-verified.
    import argparse as _ap
    _orig_load = torch.load
    def _load(*args, **kw):
        kw.setdefault("weights_only", False)
        return _orig_load(*args, **kw)
    torch.load = _load
    try:
        torch.serialization.add_safe_globals([_ap.Namespace])
    except Exception:
        pass

    sys.path.insert(0, a.repo)
    os.chdir(a.repo)                      # the repo resolves ./ckpts relatively
    import llama
    import torchaudio

    # data.utils is deliberately not imported. It pulls in pytorchvideo, which imports
    # torchvision.transforms.functional_tensor -- deleted from torchvision 0.17+. The only thing we
    # need from it is load_and_transform_audio_data, which is six lines (load, resample to MERT's
    # 24 kHz, mono, stack), so it is inlined rather than shimming a module torchvision removed.
    # Their own demo.py also calls it with a `device=` kwarg the current signature does not accept,
    # so the repo is internally drifted here anyway.
    def load_audio_24k(path):
        wav, sr = torchaudio.load(str(path))
        if sr != 24000:
            wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=24000)
        return torch.stack([torch.mean(wav, 0)], dim=0).to(dev)

    dev = "cuda"
    model = llama.load(a.ckpt, a.llama_dir, mert_path=a.mert, knn=False)
    model.eval()
    tok = model.tokenizer

    def audio_query(path):
        return model.forward_audio({"Audio": [load_audio_24k(path), 1]})

    rows = [json.loads(l) for l in open(a.manifest)]
    if a.limit:
        rows = rows[: a.limit]

    # generation probe: distinguishes a weak model from a broken integration before the sweep
    for r in rows[: a.probe]:
        for instr in ["Describe the audio.", build_instruction(r)]:
            p = llama.format_prompt(instr)
            out = model.generate({"Audio": [load_audio_24k(r["audio_path"]), 1]},
                                 [p], max_gen_len=40, temperature=0.0)
            print(f"--- {instr[:55]!r}\n    -> {str(out[0])[:170]!r}", flush=True)

    lid = {}
    for L in LETTERS:
        ids = {tok.encode(L, bos=False, eos=False)[-1],
               tok.encode("\n" + L, bos=False, eos=False)[-1]}
        lid[L] = sorted(ids)
    print("[mullama] letter variants: " + " ".join(f"{L}={lid[L]}" for L in LETTERS[:4]), flush=True)

    n = c = 0
    fout = open(a.out, "w") if a.out else None
    with torch.no_grad():
        for r in rows:
            allowed = LETTERS[: len(r.get("options") or [])]
            p = llama.format_prompt(build_instruction(r))
            ids = torch.tensor([tok.encode(p, bos=True, eos=False)], device=dev).long()
            aq = audio_query(r["audio_path"])
            with torch.cuda.amp.autocast():
                logits = model.forward_inference(aq, ids, 0)
            lp = torch.log_softmax(logits[0].float(), -1)
            pred = max(allowed, key=lambda L: max(float(lp[i]) for i in lid[L]))
            gold = str(r.get("answer_letter", "")).strip().upper()
            ok = pred == gold
            n += 1; c += int(ok)
            if fout:
                fout.write(json.dumps({"qid": r.get("id", n - 1), "focus": "base",
                                       "correct": bool(ok), "pred": pred, "gold": gold}) + "\n")
            if n % 200 == 0:
                print(f"[mullama] {n}/{len(rows)} running {100*c/n:.2f}%", flush=True)
    if fout:
        fout.close()
    print(f"[{a.tag}] ALL {100*c/n:.2f}% (n={n})", flush=True)


if __name__ == "__main__":
    main()
