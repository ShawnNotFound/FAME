"""Forced-choice scorer for LTU, LTU-AS and GAMA. Imports nothing from `fame`.

All three ship *forks* of transformers (4.28.0.dev0) whose `LlamaModel.forward` takes an extra
`audio_input` argument -- that fork is what makes them multimodal, and it cannot coexist with the
transformers version the rest of this repository uses. They therefore run in their own
environment, and this file re-implements only the forced-choice letter scoring, writing the same
per-item JSONL the rest of the evaluation reads.

  ltu     AST encoder inside the model, fed a kaldi fbank computed here.
  ltu_as  TLTR over Whisper-large-v1 features, and a *different* fork (`src/ltu_as/hf-dev`).
          LTU and LTU-AS are different models, not two checkpoints of one: different fork,
          different base and different adapter. Set WHISPER_V1 to the large-v1 checkpoint, and
          put the repository's own modified `whisper` (which adds `transcribe_audio`; stock
          openai-whisper has no such method) ahead of site-packages on the path.
  gama    CAVMAE encoder inside its own fork; audio preparation is byte-identical to LTU's. Base
          Llama-2-7b-chat-hf-qformer + stage4_ckpt/pytorch_model.bin, per the released Space's
          app.py -- not the stage5 path in gama_inf.py, which points at the authors' own cluster.

LTU and GAMA consume a fixed 1024-frame fbank at 10 ms, i.e. 10.24 s, which is what their
AudioSet-trained encoders were built for. LTU-AS goes through Whisper and takes the full clip.

Environment variables:
  KEEP_FORK      source root of the ONE transformers fork that may be importable
  ALIAS_FORK_AS  dotted name a fork imports itself under, e.g. hf.transformers.src.transformers
  WHISPER_V1     ltu_as only: path to the Whisper large-v1 checkpoint
"""
from __future__ import annotations
import argparse, json, os, sys

# Exactly one transformers fork may be importable.
# An editable install injects its path via a .pth at interpreter
# start-up. Putting GAMA's fork on PYTHONPATH therefore leaves BOTH on sys.path, and the halves get
# mixed: the config is built by one fork and type-checked by the other, which surfaces as the
# thoroughly misleading
#     ValueError: Parameter config in `LlamaForCausalLM(config)` should be an instance of
#                 class `PretrainedConfig`
# -- a message that reads like a calling-convention bug and is really a duplicated package.
# Set KEEP_FORK to the fork you want; every other known fork path is dropped from sys.path BEFORE
# transformers is imported anywhere.
_WANT = os.environ.get("KEEP_FORK")
if _WANT:
    # Prune only OTHER transformers-fork SOURCE ROOTS -- never their repo roots. GAMA's fork does
    # `from hf.transformers.src.transformers import BertTokenizer`, an absolute import that needs the
    # Space root (the directory holding `hf/`) on sys.path. A first version filtered on the substring
    # "spaces--sonalkum--GAMA" and so deleted that root too, turning the fork collision into
    # `ModuleNotFoundError: No module named 'hf'`. Match fork src dirs specifically.
    _FORKS = ("/ltu/src/ltu/hf-dev/transformers-main/src",
              "/ltu/src/ltu_as/hf-dev/transformers-main/src",
              "/hf/transformers/src")
    sys.path = [q for q in sys.path
                if q.rstrip("/") == _WANT.rstrip("/")
                or not any(q.rstrip("/").endswith(fk) for fk in _FORKS)]
    sys.path.insert(0, _WANT)
    for _m in [k for k in list(sys.modules) if k == "transformers" or k.startswith("transformers.")]:
        del sys.modules[_m]

# The second half of the same problem, and the one that actually bites.
# GAMA's fork imports ITSELF under a second name: its modeling_llama does
#     from hf.transformers.src.transformers import BertTokenizer
# while everything else imports plain `transformers`. Python caches those as two DISTINCT modules,
# so there are two PretrainedConfig classes, and `LlamaForCausalLM.from_pretrained` builds a config
# of one and type-checks it against the other -- reported as
#     ValueError: Parameter config ... should be an instance of class `PretrainedConfig`
# Deleting the Space root from sys.path only converts this into `No module named 'hf'`; the fix is to
# ALIAS the dotted name onto the already-imported module so both names are the same object.
_ALIAS = os.environ.get("ALIAS_FORK_AS")
if _ALIAS:
    # A SNAPSHOT ALIAS IS NOT ENOUGH -- this is the subtle half.
    # Copying sys.modules["transformers.X"] -> "<alias>.X" only covers submodules imported SO FAR.
    # GAMA's fork imports `hf.transformers.src.transformers.modeling_utils` LATER, which then loads a
    # SECOND copy, so LlamaPreTrainedModel ends up inheriting a different PreTrainedModel with a
    # different PretrainedConfig -- and the failure surfaces as
    #     ValueError: Parameter config ... should be an instance of class `PretrainedConfig`
    # with a traceback that never enters the copy you patched. Install a meta-path finder so EVERY
    # dotted-name import, whenever it happens, resolves to the already-imported `transformers`.
    import importlib.abc as _iabc
    import importlib.util as _iutil
    import types as _types

    class _ForkAliasFinder(_iabc.MetaPathFinder, _iabc.Loader):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == _ALIAS or fullname.startswith(_ALIAS + "."):
                return _iutil.spec_from_loader(fullname, self)
            # the intermediate packages (hf, hf.transformers, hf.transformers.src) must exist too
            if _ALIAS.startswith(fullname + "."):
                return _iutil.spec_from_loader(fullname, self)
            return None

        def create_module(self, spec):
            name = spec.name
            if name == _ALIAS or name.startswith(_ALIAS + "."):
                real = "transformers" + name[len(_ALIAS):]
                import importlib
                return importlib.import_module(real)
            m = _types.ModuleType(name); m.__path__ = []
            return m

        def exec_module(self, module):
            return None

    sys.meta_path.insert(0, _ForkAliasFinder())
    print(f"[fork] alias finder installed: {_ALIAS}.* -> transformers.*", flush=True)

import numpy as np
import torch

LETTERS = [chr(65 + i) for i in range(26)]
TEMPLATE = ("### Instruction:\n{instruction}\n\n### Response:\n")


def fbank_10s(path: str) -> torch.Tensor:
    import torchaudio
    wav, sr = torchaudio.load(path)
    wav = wav - wav.mean()
    fb = torchaudio.compliance.kaldi.fbank(
        wav, htk_compat=True, sample_frequency=sr, use_energy=False,
        window_type="hanning", num_mel_bins=128, dither=0.0, frame_shift=10)
    tgt = 1024
    p = tgt - fb.shape[0]
    if p > 0:
        fb = torch.nn.ZeroPad2d((0, 0, 0, p))(fb)
    elif p < 0:
        fb = fb[:tgt, :]
    return (fb + 5.081) / 4.4849


def build_prompt(row) -> str:
    opts = row.get("options") or []
    lines = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
    q = row.get("question", "").strip()
    instr = (f"{q}\n{lines}\n"
             f"Answer with the single letter of the correct option.")
    return TEMPLATE.format(instruction=instr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["ltu", "ltu_as", "gama"], default="ltu")
    ap.add_argument("--base", required=True, help="base model directory")
    ap.add_argument("--ckpt", required=True, help="the released adapter checkpoint")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default="ltu")
    a = ap.parse_args()

    from transformers import LlamaForCausalLM, LlamaTokenizer
    import transformers
    print(f"[ltu] transformers {transformers.__version__} from {transformers.__file__}", flush=True)
    from peft import LoraConfig, get_peft_model

    dev = "cuda"
    tok = LlamaTokenizer.from_pretrained(a.base)
    # GAMA runs in fp32, and this is not cosmetic. Its own app.py has the `.half()` on the audio
    # tensor COMMENTED OUT and gama_inf.py has the torch_dtype commented out too -- i.e. the released
    # configuration is full precision. Loading fp16 and halving the fbank makes GAMA emit EOS as its
    # very first token, so every answer is empty and the letter scorer falls through to "A" for 100%
    # of items, which is easy to mistake for a property of the model.
    _dt = torch.float32 if a.variant == "gama" else torch.float16
    model = LlamaForCausalLM.from_pretrained(a.base, device_map="auto", torch_dtype=_dt)
    # LTU keeps the audio-encoder LayerNorms in fp32; leaving them fp16 silently degrades the encoder
    for n, p in model.named_parameters():
        if "audio_encoder" in n and "ln" in n and p.dtype == torch.float16:
            p.data = p.data.float()
    # GAMA uses dropout 0.0, LTU 0.05. Dropout is inert at eval, but the LoRA module names must
    # match the checkpoint's keys, so the config still has to be the one the ckpt was saved under.
    cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                     lora_dropout=0.0 if a.variant == "gama" else 0.05,
                     bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    sd = torch.load(a.ckpt, map_location="cpu")
    miss, unexpected = model.load_state_dict(sd, strict=False)
    # a silently-unloaded checkpoint scores the base LLM and looks like a real result
    loaded = len(sd) - len(unexpected)
    print(f"[ltu] ckpt tensors {len(sd)} | applied {loaded} | unexpected {len(unexpected)}", flush=True)
    if loaded == 0:
        raise SystemExit("[ltu] NO checkpoint tensors applied -- this would score the base LLM, abort")
    model.config.pad_token_id = tok.pad_token_id = 0
    model.config.bos_token_id = 1
    model.config.eos_token_id = 2
    model.eval()

    # LTU-AS reads Whisper-large-v1 TLTR features. The upstream pipeline extracts them to .npz
    # first; at (32, 25, 1280) fp16 that is ~2 MB per clip, so they are computed in the same pass
    # instead -- same arithmetic, no intermediate files.
    _wmodel = None

    def _whisper_feat(path):
        nonlocal _wmodel
        import skimage.measure          # only this variant needs it
        from whisper.model import Whisper, ModelDimensions
        if _wmodel is None:
            ck = torch.load(os.environ["WHISPER_V1"], map_location="cpu")
            _wmodel = Whisper(ModelDimensions(**ck["dims"]))
            # strict=False, exactly as their extract_whisper_feature.py does: their Whisper class
            # is encoder-only, so every decoder.* key in the official large-v1 checkpoint is
            # unexpected by design and strict=True would raise on all of them.
            _wmodel.load_state_dict(ck["model_state_dict"], strict=False)
            _wmodel = _wmodel.to(dev).eval()
            print("[ltu_as] whisper-large-v1 loaded for TLTR features", flush=True)
        _, rep = _wmodel.transcribe_audio(path)
        rep = torch.permute(rep[0], (2, 0, 1)).detach().cpu().numpy()
        rep = skimage.measure.block_reduce(rep, (1, 20, 1), np.mean)
        return torch.from_numpy(rep[1:])          # upstream drops the first layer

    rows = [json.loads(l) for l in open(a.manifest)]
    if a.limit:
        rows = rows[: a.limit]
    # Two token variants per letter, and getting this wrong is silent.
    # SentencePiece encodes "A" as the word-boundary form ▁A (319) but a LINE-INITIAL "A" as the raw
    # piece A (29909). Our prompt ends with "### Response:\n", so the model emits the line-initial
    # form -- scoring only ▁A made the model look sub-chance (16.67%) with 22 of 24 answers on "B",
    # which reads exactly like a broken model rather than a broken scorer. Score BOTH and take the
    # better, mirroring build_answer_token_table() in the main harness.
    def _variants(L):
        ids = {tok(L, add_special_tokens=False)["input_ids"][-1],
               tok("\n" + L, add_special_tokens=False)["input_ids"][-1]}
        return sorted(ids)
    # All 26 letters, not the first 10. MMAU contains items with more than ten options, and
    # capping at A-J crashed the sweep with KeyError: 'K' after 1376 of 3336 rows.
    lid = {L: _variants(L) for L in LETTERS}
    print("[ltu] letter token variants: " + " ".join(f"{L}={lid[L]}" for L in LETTERS[:4]), flush=True)

    n = c = 0
    with open(a.out, "w") as fout, torch.no_grad():
        for r in rows:
            opts = r.get("options") or []
            allowed = LETTERS[: len(opts)]
            ids = tok(build_prompt(r), return_tensors="pt")["input_ids"].to(dev)
            if a.variant == "ltu_as":
                au = _whisper_feat(str(r["audio_path"])).unsqueeze(0).half().to(dev)
            else:
                au = fbank_10s(str(r["audio_path"])).unsqueeze(0).to(dev)
                au = au.float() if a.variant == "gama" else au.half()
            out = model(input_ids=ids, audio_input=au)
            lp = torch.log_softmax(out.logits[0, -1].float(), -1)
            pred = max(allowed, key=lambda L: max(float(lp[i]) for i in lid[L]))
            gold = str(r.get("answer_letter", "")).strip().upper()
            ok = pred == gold
            n += 1; c += int(ok)
            fout.write(json.dumps({"qid": r.get("id", n - 1), "focus": "base",
                                   "correct": bool(ok), "pred": pred, "gold": gold}) + "\n")
            if n % 200 == 0:
                print(f"[ltu] {n}/{len(rows)}  running {100*c/n:.2f}%", flush=True)
    print(f"[{a.tag}] ALL {100*c/n:.2f}% (n={n})", flush=True)


if __name__ == "__main__":
    main()
