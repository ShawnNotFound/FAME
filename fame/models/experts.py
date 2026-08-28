from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from .aux_heads import build_aux_head


@dataclass
class ExpertInitConfig:
    """How the five aspect experts are built.

    FAME uses one mode: a frozen copy of the host LALM's own audio encoder, shared by all
    five experts, with a trainable per-expert adapter on top.
    """

    shared_backbone: str = "qwen_audio"
    model_name_or_path: str | None = None
    freeze_backbone: bool = True
    adapter_dim: int = 1024


def parse_expert_init(raw_config: dict[str, Any]) -> ExpertInitConfig:
    raw = raw_config.get("expert_init") or {}
    if not isinstance(raw, dict):
        raise ValueError("moe.expert_init must be a mapping")
    return ExpertInitConfig(
        shared_backbone=str(raw.get("shared_backbone", "qwen_audio")),
        model_name_or_path=(str(raw["model_name_or_path"]) if raw.get("model_name_or_path") else None),
        freeze_backbone=bool(raw.get("freeze_backbone", True)),
        adapter_dim=int(raw.get("adapter_dim", raw_config.get("hidden_size", 1024))),
    )


class QwenAudioBackbone(nn.Module):
    """Shared backbone = Qwen2-Audio's OWN audio encoder (1280-d, ~640M, Whisper-large-v3
    scale), initialized from the Qwen2-Audio checkpoint's `audio_tower.*` weights. This is
    the strong encoder native Qwen uses; starting the MoE from it (instead of whisper-small)
    aims to match/beat native Qwen. Consumes 128-mel features via the Qwen feature extractor."""

    def __init__(self, model_name_or_path: str, freeze_backbone: bool = False) -> None:
        super().__init__()
        try:
            from transformers import AutoConfig, AutoFeatureExtractor
            from transformers.models.qwen2_audio.modeling_qwen2_audio import Qwen2AudioEncoder
        except Exception as exc:  # pragma: no cover
            raise ImportError("transformers with Qwen2-Audio support is required for shared_backbone=qwen_audio") from exc
        self.model_name = model_name_or_path
        audio_cfg = AutoConfig.from_pretrained(model_name_or_path).audio_config
        self.encoder = Qwen2AudioEncoder(audio_cfg)
        self._load_audio_tower_weights(model_name_or_path)
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_name_or_path)
        self.hidden_size = int(audio_cfg.d_model)              # 1280
        self.expected_mel_len = int(audio_cfg.max_source_positions) * 2  # 3000
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for parameter in self.encoder.parameters():
                parameter.requires_grad_(False)

    def _load_audio_tower_weights(self, model_name_or_path: str) -> None:
        import glob
        import json
        import os
        from safetensors.torch import load_file

        idx_files = glob.glob(os.path.join(model_name_or_path, "*.index.json"))
        prefix = "audio_tower."
        state: dict[str, torch.Tensor] = {}
        if idx_files:
            weight_map = json.load(open(idx_files[0]))["weight_map"]
            shards = sorted({v for k, v in weight_map.items() if k.startswith(prefix)})
            for shard in shards:
                tensors = load_file(os.path.join(model_name_or_path, shard))
                for k, v in tensors.items():
                    if k.startswith(prefix):
                        state[k[len(prefix):]] = v
        else:  # single-file checkpoint
            for f in glob.glob(os.path.join(model_name_or_path, "*.safetensors")):
                tensors = load_file(f)
                for k, v in tensors.items():
                    if k.startswith(prefix):
                        state[k[len(prefix):]] = v
        missing, unexpected = self.encoder.load_state_dict(state, strict=False)
        n = sum(p.numel() for p in self.encoder.parameters())
        print(f"[qwen_audio] loaded {len(state)} audio_tower tensors into Qwen2AudioEncoder "
              f"({n:,} params); missing={len(missing)} unexpected={len(unexpected)}")

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim == 3:
            audio = audio.squeeze(1)
        wav = audio.detach().to(torch.float32)
        arrays = [row.cpu().numpy() for row in wav]
        feats = self.feature_extractor(
            arrays, sampling_rate=16000, return_tensors="pt", padding="max_length",
        ).input_features
        # encoder requires mel length == expected_mel_len (pad/truncate defensively)
        if feats.shape[-1] != self.expected_mel_len:
            if feats.shape[-1] > self.expected_mel_len:
                feats = feats[..., : self.expected_mel_len]
            else:
                pad = self.expected_mel_len - feats.shape[-1]
                feats = torch.nn.functional.pad(feats, (0, pad))
        param = next(self.encoder.parameters())
        feats = feats.to(device=param.device, dtype=param.dtype)
        return self.encoder(feats).last_hidden_state


class Gemma3nAudioBackbone(nn.Module):
    """Shared backbone = Gemma-3n's OWN audio encoder (USM-style conformer, 1536-d, 128-mel).

    Built the same way as QwenAudioBackbone: instantiate the bare encoder from `audio_config` and
    load only the `model.audio_tower.*` shards, so the 11 GB vision+text stack never touches the GPU.
    The output taken is the raw conformer hidden state, before `embed_audio` projects it into the
    2048-d text space — the same level at which the Qwen and Phi experts are built.
    """

    def __init__(self, model_name_or_path: str, freeze_backbone: bool = True) -> None:
        super().__init__()
        import glob
        import json
        import os
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoFeatureExtractor
        from transformers.models.gemma3n.modeling_gemma3n import Gemma3nAudioEncoder

        cfg = AutoConfig.from_pretrained(model_name_or_path)
        self.encoder = Gemma3nAudioEncoder(cfg.audio_config)
        prefix = "model.audio_tower."
        state: dict[str, torch.Tensor] = {}
        idx = glob.glob(os.path.join(model_name_or_path, "*.index.json"))
        wmap = json.load(open(idx[0]))["weight_map"] if idx else {}
        shards = sorted({v for k, v in wmap.items() if k.startswith(prefix)}) or [
            os.path.basename(f) for f in glob.glob(os.path.join(model_name_or_path, "*.safetensors"))]
        for shard in shards:
            for k, v in load_file(os.path.join(model_name_or_path, shard)).items():
                if k.startswith(prefix):
                    state[k[len(prefix):]] = v
        missing, unexpected = self.encoder.load_state_dict(state, strict=False)
        n = sum(p.numel() for p in self.encoder.parameters())
        print(f"[gemma3n] loaded {len(state)} audio_tower tensors into Gemma3nAudioEncoder "
              f"({n:,} params); missing={len(missing)} unexpected={len(unexpected)}")
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_name_or_path)
        self.hidden_size = int(cfg.audio_config.hidden_size)     # 1536
        self.encoder.to(torch.bfloat16)
        self._off: torch.Tensor | None = None    # constant pedestal, filled on first forward
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for p in self.encoder.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim == 3:
            audio = audio.squeeze(1)
        arrays = [row.detach().to(torch.float32).cpu().numpy() for row in audio]
        out = self.feature_extractor(arrays, sampling_rate=16000, return_tensors="pt")
        param = next(self.encoder.parameters())
        feats = out["input_features"].to(param.device, param.dtype)
        mask = out["input_features_mask"].to(param.device)
        # the tower's second argument is a PADDING mask (True = pad), hence the inversion
        out = self.encoder(feats, ~mask, return_dict=True)
        return (out.last_hidden_state.float() - self._offset()).contiguous()

    def _offset(self) -> torch.Tensor:
        """The tower's constant output pedestal, measured once as its response to silence.

        Unlike the Qwen/AF3/Phi towers, Gemma-3n's raw `last_hidden_state` is dominated by a large
        fixed vector: global std 43.4 against an across-time std of 0.01, i.e. the audio-dependent
        part is ~1e-4 of the magnitude. Measured on the FULL model's own audio_tower as well as this
        one (cos 0.999995 between them), so it is a property of Gemma, not of how we load it.

        Left in place, it is catastrophic *and silent*: cosine similarity between the tower's
        encoding of a 440 Hz tone and of white noise is 1.0000, so the 256-d expert adapters see
        essentially no signal and learn a constant. That is exactly what happened on the first
        attempt: the between-item cosine was 1.0000, i.e. identical features for different clips.

        Gemma's own pipeline never hits this because `embed_audio` renormalises before the LLM sees
        the tokens; the expert path taps the raw encoder level, as it does for every other backbone.
        Subtracting a FIXED reference (rather than each clip's own time-mean) is what keeps
        clip-level DC: per-clip subtraction drives that to exactly 0 for every clip, discarding real
        information, while this leaves distinct per-clip norms (2.7-5.4 across probe signals) and a
        sensible similarity structure (tone/chirp 0.43 > tone/noise 0.20).

        Computed lazily: a 681M-param conformer forward is slow on CPU, and at construction time the
        module has usually not been moved to the GPU yet.
        """
        if self._off is None:
            param = next(self.encoder.parameters())
            silence = torch.zeros(1, 16000 * 10, device=param.device)
            arrays = [silence[0].to(torch.float32).cpu().numpy()]
            fo = self.feature_extractor(arrays, sampling_rate=16000, return_tensors="pt")
            f = fo["input_features"].to(param.device, param.dtype)
            m = fo["input_features_mask"].to(param.device)
            ref = self.encoder(f, ~m, return_dict=True).last_hidden_state.float()
            self._off = ref.mean(1, keepdim=True)      # (1, 1, D), broadcasts over any frame count
        return self._off


class AF3AudioBackbone(nn.Module):
    """Shared backbone = Audio-Flamingo-3's OWN audio encoder (AF-Whisper, 1280-d, 128-mel,
    Whisper-large-v3 scale), initialized from the audio-flamingo-3-hf `audio_tower.*` weights.
    Faithful per-backbone replication: experts specialize on AF3's own audio representation."""

    def __init__(self, model_name_or_path: str, freeze_backbone: bool = True) -> None:
        super().__init__()
        from transformers import AutoConfig, AutoProcessor
        from transformers.models.audioflamingo3.modeling_audioflamingo3 import AudioFlamingo3Encoder
        cfg = AutoConfig.from_pretrained(model_name_or_path).audio_config
        self.encoder = AudioFlamingo3Encoder(cfg)
        self._load_audio_tower_weights(model_name_or_path)
        proc = AutoProcessor.from_pretrained(model_name_or_path)
        self.feature_extractor = getattr(proc, "feature_extractor", proc)
        self.hidden_size = int(cfg.hidden_size)                    # 1280
        self.expected_mel_len = int(cfg.max_source_positions) * 2  # 3000
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for p in self.encoder.parameters():
                p.requires_grad_(False)

    def _load_audio_tower_weights(self, path: str) -> None:
        import glob, json, os
        from safetensors.torch import load_file
        prefix = "audio_tower."
        state: dict[str, torch.Tensor] = {}
        idx = glob.glob(os.path.join(path, "*.index.json"))
        if idx:
            wm = json.load(open(idx[0]))["weight_map"]
            for shard in sorted({v for k, v in wm.items() if k.startswith(prefix)}):
                for k, v in load_file(os.path.join(path, shard)).items():
                    if k.startswith(prefix):
                        state[k[len(prefix):]] = v
        else:
            for f in glob.glob(os.path.join(path, "*.safetensors")):
                for k, v in load_file(f).items():
                    if k.startswith(prefix):
                        state[k[len(prefix):]] = v
        missing, unexpected = self.encoder.load_state_dict(state, strict=False)
        print(f"[af3] loaded {len(state)} audio_tower tensors into AudioFlamingo3Encoder "
              f"({sum(p.numel() for p in self.encoder.parameters()):,} params); "
              f"missing={len(missing)} unexpected={len(unexpected)}")

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim == 3:
            audio = audio.squeeze(1)
        arrays = [row.detach().to(torch.float32).cpu().numpy() for row in audio]
        feats = self.feature_extractor(
            arrays, sampling_rate=16000, return_tensors="pt", padding="max_length",
        ).input_features
        if feats.shape[-1] != self.expected_mel_len:
            if feats.shape[-1] > self.expected_mel_len:
                feats = feats[..., : self.expected_mel_len]
            else:
                feats = torch.nn.functional.pad(feats, (0, self.expected_mel_len - feats.shape[-1]))
        param = next(self.encoder.parameters())
        feats = feats.to(device=param.device, dtype=param.dtype)
        fmask = torch.ones(feats.shape[0], feats.shape[-1], device=param.device, dtype=torch.long)
        return self.encoder(feats, input_features_mask=fmask).last_hidden_state


class VoxtralAudioBackbone(nn.Module):
    """Shared backbone = Voxtral-Mini-3B's OWN audio encoder (Whisper-large-v3 scale, 1280-d,
    128-mel), initialized from the `audio_tower.*` weights. Faithful per-backbone replication for the
    one non-Qwen-family backbone in the study.

    Convenient accident: the tower emits (1500, 1280) for a 30 s clip, identical to Qwen2-Audio's and
    AF3's, so the five expert adapters carry over at their existing dimensions.

    Taps `last_hidden_state` deliberately. Voxtral's get_audio_features reshapes that by
    audio_config.intermediate_size (5120 = 1280x4) and projects to the 3072-d LLM space; the expert
    path wants the raw encoder level, as it does for every other backbone."""

    def __init__(self, model_name_or_path: str, freeze_backbone: bool = True) -> None:
        super().__init__()
        from .backbones.voxtral import _prepare_imports
        _prepare_imports()   # tokenizer-repr patch + mistral-common on sys.path; see the wrapper
        from transformers import AutoConfig, AutoProcessor
        from transformers.models.voxtral.modeling_voxtral import VoxtralEncoder
        cfg = AutoConfig.from_pretrained(model_name_or_path).audio_config
        self.encoder = VoxtralEncoder(cfg)
        self._load_audio_tower_weights(model_name_or_path)
        proc = AutoProcessor.from_pretrained(model_name_or_path)
        self.feature_extractor = getattr(proc, "feature_extractor", proc)
        self.hidden_size = int(cfg.hidden_size)                    # 1280
        self.expected_mel_len = int(cfg.max_source_positions) * 2  # 3000
        self._off = None                                           # see _offset(): pedestal fix
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for p in self.encoder.parameters():
                p.requires_grad_(False)

    def _load_audio_tower_weights(self, path: str) -> None:
        import glob, json, os
        from safetensors.torch import load_file
        prefix = "audio_tower."
        state: dict[str, torch.Tensor] = {}
        idx = glob.glob(os.path.join(path, "*.index.json"))
        if idx:
            wm = json.load(open(idx[0]))["weight_map"]
            for shard in sorted({v for k, v in wm.items() if k.startswith(prefix)}):
                for k, v in load_file(os.path.join(path, shard)).items():
                    if k.startswith(prefix):
                        state[k[len(prefix):]] = v
        else:
            for f in glob.glob(os.path.join(path, "*.safetensors")):
                for k, v in load_file(f).items():
                    if k.startswith(prefix):
                        state[k[len(prefix):]] = v
        if not state:
            raise RuntimeError(f"no audio_tower.* tensors found under {path}")
        missing, unexpected = self.encoder.load_state_dict(state, strict=False)
        print(f"[voxtral] loaded {len(state)} audio_tower tensors into VoxtralEncoder "
              f"({sum(p.numel() for p in self.encoder.parameters()):,} params); "
              f"missing={len(missing)} unexpected={len(unexpected)}")

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim == 3:
            audio = audio.squeeze(1)
        arrays = [row.detach().to(torch.float32).cpu().numpy() for row in audio]
        feats = self.feature_extractor(
            arrays, sampling_rate=16000, return_tensors="pt", padding="max_length",
        ).input_features
        if feats.shape[-1] != self.expected_mel_len:
            if feats.shape[-1] > self.expected_mel_len:
                feats = feats[..., : self.expected_mel_len]
            else:
                feats = torch.nn.functional.pad(feats, (0, self.expected_mel_len - feats.shape[-1]))
        param = next(self.encoder.parameters())
        feats = feats.to(device=param.device, dtype=param.dtype)
        h = self.encoder(feats, return_dict=True).last_hidden_state
        return (h.float() - self._offset()).to(h.dtype).contiguous()

    def _offset(self) -> torch.Tensor:
        """This tower's constant output pedestal, measured once as its response to silence.

        Voxtral is a MILD case of the failure that wrecked Gemma-3n, and the distinction matters
        because the two call for different confidence. Gemma was degenerate: across-time std 0.01
        against a global std of 43.4, ratio ~1e-4, i.e. the tower emitted a constant and nothing
        else. Voxtral's ratio is 0.653 (Qwen2-Audio 0.850, AF3 0.852) -- the time-varying part is
        real and large, so the encoder is genuinely listening.

        What is off is the TIME-POOLED view, which is what the expert adapters reduce to. Measured on 10 s test
        signals, cosine between mean-pooled encodings:

                        raw                              minus-silence
            voxtral     tone/noise .9903  noise/chirp .9927    .7473  .7833
            qwen_audio  tone/noise .4579  noise/chirp .3699    .5262  .5066
            af3         tone/noise .6240  noise/chirp .5036    .5926  .5161

        Raw, ~99% of Voxtral's pooled vector is a direction shared by a tone, white noise and a
        chirp alike; the adapters would have to spend capacity cancelling it before any discrimination
        starts. Subtracting the silence response restores a sensible structure at ordinary strength
        (tone/chirp .906 > noise/chirp .783 > tone/noise .747 -- the chirp is the tonal one, so that
        ordering is the right one). Note the fix is NOT applied blindly: on Qwen2-Audio and AF3 the
        same subtraction is neutral-to-harmful, which is why only Gemma and Voxtral carry it.

        A FIXED reference rather than each clip's own time-mean, for the reason in
        `Gemma3nAudioBackbone._offset`: per-clip subtraction would zero clip-level DC, which is real
        information. Computed lazily so it runs on the GPU after `.to(device)`, not at construction.
        """
        if self._off is None:
            param = next(self.encoder.parameters())
            import numpy as np
            arrays = [np.zeros(16000 * 10, dtype=np.float32)]
            f = self.feature_extractor(
                arrays, sampling_rate=16000, return_tensors="pt", padding="max_length",
            ).input_features
            if f.shape[-1] > self.expected_mel_len:
                f = f[..., : self.expected_mel_len]
            elif f.shape[-1] < self.expected_mel_len:
                f = torch.nn.functional.pad(f, (0, self.expected_mel_len - f.shape[-1]))
            f = f.to(device=param.device, dtype=param.dtype)
            ref = self.encoder(f, return_dict=True).last_hidden_state.float()
            self._off = ref.mean(1, keepdim=True)      # (1, 1, D), broadcasts over any frame count
        return self._off


class UltravoxAudioBackbone(nn.Module):
    """Shared backbone = Ultravox-v0.5's OWN audio encoder — Whisper-large-v3-turbo (1280-d, 128-mel),
    initialized from the `audio_tower.*` weights in the Ultravox checkpoint. Faithful per-backbone
    replication for the first *Llama*-LLM entry in the study.

    Same convenient accident as Voxtral and AF3: the tower emits (1500, 1280) for a 30 s clip, exactly
    Qwen2-Audio's shape, so the five expert adapters carry over at their existing dimensions.

    Taps `last_hidden_state` deliberately, i.e. BEFORE StackAudioFrames (stack_factor 8) and the
    swiglu projector that turn 1500 frames into the 188 LLM-dim tokens the language model sees. The
    expert path wants the raw encoder level, as it does for every other backbone.

    Loads the encoder standalone rather than via UltravoxModel: instantiating the full model would
    pull in the 8B Llama, and stage-1 is meant to fit on a 24 GB A5000 with only the tower resident.
    """

    def __init__(self, model_name_or_path: str, freeze_backbone: bool = True) -> None:
        super().__init__()
        from transformers import AutoConfig, AutoProcessor
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        # get_class_from_dynamic_module, not importlib on the file: ultravox_model.py does
        # `from .ultravox_config import ...`, which only resolves through the transformers module
        # cache machinery.
        enc_cls = get_class_from_dynamic_module(
            "ultravox_model.ModifiedWhisperEncoder", model_name_or_path)
        cfg = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True).audio_config
        self.encoder = enc_cls(cfg)
        self.encoder.init_latency_mask(None, dtype=torch.float32)   # non-streaming; sets the buffer to None
        self._load_audio_tower_weights(model_name_or_path)
        # Via UltravoxProcessor, NOT WhisperFeatureExtractor.from_pretrained(model_name_or_path):
        # the preprocessor_config.json shipped in the repo is stale and says feature_size 80, while
        # the tower's conv1 wants the 128 mel bins of whisper-large-v3-turbo. UltravoxProcessor
        # resolves the extractor from audio_config._name_or_path instead, so reusing it gets the 128
        # the encoder was actually trained on. Loading it plainly fails with a shape error at conv1
        # rather than silently, which is the only reason this was cheap to find.
        self.feature_extractor = AutoProcessor.from_pretrained(
            model_name_or_path, trust_remote_code=True).audio_processor.feature_extractor
        self.hidden_size = int(cfg.d_model)                         # 1280
        self.expected_mel_len = int(cfg.max_source_positions) * 2   # 3000
        self._off = None                                            # see _offset(): pedestal fix
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for p in self.encoder.parameters():
                p.requires_grad_(False)

    def _load_audio_tower_weights(self, path: str) -> None:
        import glob, json, os
        from safetensors.torch import load_file
        prefix = "audio_tower."
        state: dict[str, torch.Tensor] = {}
        idx = glob.glob(os.path.join(path, "*.index.json"))
        if idx:
            wm = json.load(open(idx[0]))["weight_map"]
            for shard in sorted({v for k, v in wm.items() if k.startswith(prefix)}):
                for k, v in load_file(os.path.join(path, shard)).items():
                    if k.startswith(prefix):
                        state[k[len(prefix):]] = v
        else:
            for f in glob.glob(os.path.join(path, "*.safetensors")):
                for k, v in load_file(f).items():
                    if k.startswith(prefix):
                        state[k[len(prefix):]] = v
        if not state:
            raise RuntimeError(f"no audio_tower.* tensors found under {path}")
        missing, unexpected = self.encoder.load_state_dict(state, strict=False)
        print(f"[ultravox] loaded {len(state)} audio_tower tensors into ModifiedWhisperEncoder "
              f"({sum(p.numel() for p in self.encoder.parameters()):,} params); "
              f"missing={len(missing)} unexpected={len(unexpected)}")

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim == 3:
            audio = audio.squeeze(1)
        arrays = [row.detach().to(torch.float32).cpu().numpy() for row in audio]
        feats = self.feature_extractor(
            arrays, sampling_rate=16000, return_tensors="pt", padding="max_length",
        ).input_features
        if feats.shape[-1] != self.expected_mel_len:
            if feats.shape[-1] > self.expected_mel_len:
                feats = feats[..., : self.expected_mel_len]
            else:
                feats = torch.nn.functional.pad(feats, (0, self.expected_mel_len - feats.shape[-1]))
        param = next(self.encoder.parameters())
        feats = feats.to(device=param.device, dtype=param.dtype)
        # audio_len omitted on purpose: every clip is padded to the full 30 s window here, so the
        # length-derived attention mask would be all-ones anyway, and passing it would make the
        # expert features depend on pre-padding duration in a way no other backbone's do.
        h = self.encoder(feats, return_dict=True).last_hidden_state
        return (h.float() - self._offset()).to(h.dtype).contiguous()

    def _offset(self) -> torch.Tensor:
        """This tower's constant output pedestal, measured once as its response to silence.

        Ultravox carries the same correction as Voxtral, and for the same reason. Its magnitude
        decomposition is healthy — across-time std 0.334 against a global std 0.406,
        ratio 0.824, right beside Qwen2-Audio (0.850) and AF3 (0.852) and nowhere near Gemma-3n's
        degenerate 1e-4 — so the encoder is genuinely listening. What is off is the TIME-POOLED view,
        which is exactly what the 256-d expert adapters reduce to. Cosines between mean-pooled
        encodings of 10 s probe signals:

                        raw                                minus-silence
            ultravox    tone/noise .9603  noise/chirp .9627    .5832  .5960
            voxtral     tone/noise .9903  noise/chirp .9927    .7473  .7833
            qwen_audio  tone/noise .4579  noise/chirp .3699    .5262  .5066
            af3         tone/noise .6240  noise/chirp .5036    .5926  .5161

        Raw, a tone, white noise and a chirp pool to vectors 96%+ aligned; the adapters would spend
        their capacity cancelling that shared direction before any discrimination began. Subtracting
        the silence response lands this tower squarely in the Qwen2-Audio/AF3 band (.583/.596) —
        closer to those references than the fixed Voxtral is — and leaves the sensible ordering
        tone/chirp .842 > noise/chirp .596 > tone/noise .583, the chirp being the tonal one.

        A FIXED reference rather than each clip's own time-mean, for the reason in
        `Gemma3nAudioBackbone._offset`: per-clip subtraction would zero clip-level DC, which is real
        information. Computed lazily so it runs on the GPU after `.to(device)`, not at construction.
        """
        if self._off is None:
            import numpy as np
            param = next(self.encoder.parameters())
            f = self.feature_extractor(
                [np.zeros(16000 * 10, dtype=np.float32)], sampling_rate=16000,
                return_tensors="pt", padding="max_length",
            ).input_features
            if f.shape[-1] > self.expected_mel_len:
                f = f[..., : self.expected_mel_len]
            elif f.shape[-1] < self.expected_mel_len:
                f = torch.nn.functional.pad(f, (0, self.expected_mel_len - f.shape[-1]))
            f = f.to(device=param.device, dtype=param.dtype)
            ref = self.encoder(f, return_dict=True).last_hidden_state.float()
            self._off = ref.mean(1, keepdim=True)      # (1, 1, D), broadcasts over any frame count
        return self._off


class OmniAudioBackbone(nn.Module):
    """Shared backbone = Qwen2.5-Omni-3B's OWN audio path (get_audio_features -> LLM-dim audio tokens).
    Experts specialize on the exact audio representation the Omni Thinker consumes."""

    def __init__(self, model_name_or_path: str, freeze_backbone: bool = True) -> None:
        super().__init__()
        import gc, numpy as np
        from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor
        path = model_name_or_path or "Qwen/Qwen2.5-Omni-3B"
        self.processor = Qwen2_5OmniProcessor.from_pretrained(path)
        model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        self.audio_tower = model.audio_tower
        self._get_audio_features = model.get_audio_features
        self._dtype = next(self.audio_tower.parameters()).dtype
        # drop the LLM decoder to free memory; keep only the audio path
        try:
            model.model.layers = nn.ModuleList()
            model.lm_head = nn.Identity()
        except Exception:
            pass
        gc.collect()
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for p in self.audio_tower.parameters():
                p.requires_grad_(False)
        # probe the output dim (via the proper apply_chat_template feature extraction)
        with torch.no_grad():
            self.hidden_size = int(self._audio_feats(np.zeros(16000, dtype=np.float32),
                                                     next(self.audio_tower.parameters()).device).shape[-1])

    def _audio_feats(self, wav: "np.ndarray", dev) -> torch.Tensor:
        import numpy as np
        conv = [{"role": "user", "content": [{"type": "audio", "audio": np.asarray(wav, dtype=np.float32)},
                                             {"type": "text", "text": "."}]}]
        inp = self.processor.apply_chat_template(conv, tokenize=True, add_generation_prompt=True,
                                                 return_dict=True, return_tensors="pt")
        feats = inp["input_features"].to(dev, self._dtype)
        fam = inp.get("feature_attention_mask")
        fam = fam.to(dev) if fam is not None else None
        return self._get_audio_features(feats, feature_attention_mask=fam, return_dict=True).last_hidden_state

    @torch.no_grad()
    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim == 3:
            audio = audio.squeeze(1)
        dev = next(self.audio_tower.parameters()).device
        outs = []
        for row in audio:
            wav = row.detach().to(torch.float32).cpu().numpy()
            af = self._audio_feats(wav, dev)
            outs.append(af[0] if af.ndim == 3 else af)
        maxT = max(o.shape[0] for o in outs)
        padded = [torch.nn.functional.pad(o, (0, 0, 0, maxT - o.shape[0])) for o in outs]
        return torch.stack(padded, 0).float()

class GLM4VoiceAudioBackbone(nn.Module):
    """GLM-4-Voice-9B's tower: a 16-layer Whisper-large encoder with a VQ bottleneck at the top
    (`WhisperVQEncoder`, 344M). This backbone's LLM has no projector at all --
    audio reaches GLM-4-9B as ordinary vocabulary tokens `<|audio_N|>`, one per codebook entry.

    The tap point looked like an open design question and is not one. The encoder quantises at
    `quantize_position` == `encoder_layers` == 16, i.e. at the very end, and then adds a positional
    embedding, so its plain `last_hidden_state` is

        codebook(quantized_token_ids) + embed_positions2

    -- checked exactly (allclose, atol 1e-5). So the ordinary `last_hidden_state` tap that the
    other backbones use carries the same information the language model receives: 12.5 Hz, 375
    frames per 30 s, drawn from 16384 possible vectors. Tapping before the quantiser instead would
    hand the experts continuous detail the language model itself never sees, so the tap is taken
    after it.
    """

    def __init__(self, model_name_or_path: str, freeze_backbone: bool = True) -> None:
        super().__init__()
        import os
        import sys as _sys

        # The quantiser is not a transformers model: it lives in the cloned GLM-4-Voice repo and is
        # a SEPARATE checkpoint (THUDM/glm-4-voice-tokenizer) from the 9B LM.
        repo = os.environ.get("GLM4V_REPO", "GLM-4-Voice")
        if repo not in _sys.path:
            _sys.path.insert(0, repo)
        from transformers import WhisperFeatureExtractor

        # The repo pins an old transformers and imports `is_flash_attn_greater_or_equal_2_10`, which
        # 5.3.0.dev0 removed. The shim is retained only so the class can be IMPORTED under
        # `audio_reasoning` (diagnostics, config loading); it is not enough to run there -- see
        # `_assert_weights_loaded`, which refuses. BOTH STAGES OF THIS BACKBONE RUN UNDER `phi4`,
        # like Phi-4-mm and Ultravox before it. The symbol is only consulted to pick a
        # flash-attention code path, and we never enable flash attention.
        import transformers.utils as _tu
        if not hasattr(_tu, "is_flash_attn_greater_or_equal_2_10"):
            _tu.is_flash_attn_greater_or_equal_2_10 = lambda *a, **k: False
        from speech_tokenizer.modeling_whisper import WhisperVQEncoder

        self.encoder = WhisperVQEncoder.from_pretrained(model_name_or_path)
        self._assert_weights_loaded(model_name_or_path)
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(model_name_or_path)
        self.hidden_size = int(self.encoder.config.d_model)          # 1280
        # The feature extractor must pad to a multiple of this or the pooled/quantised length and the
        # attention mask disagree; utils.extract_speech_token derives it the same way.
        self._stride = int(self.encoder.conv1.stride[0] * self.encoder.conv2.stride[0]
                           * (self.encoder.config.pooling_kernel_size or 1)
                           * self.feature_extractor.hop_length)
        print(f"[glm4voice] tower loaded: {len(self.encoder.layers)} layers, "
              f"{sum(p.numel() for p in self.encoder.parameters()):,} params, d_model "
              f"{self.hidden_size}, quantize@{self.encoder.config.quantize_position}, "
              f"vocab {self.encoder.config.quantize_vocab_size}, stride {self._stride}")
        self._off = None                                            # see _offset(): pedestal fix
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for p in self.encoder.parameters():
                p.requires_grad_(False)

    def _assert_weights_loaded(self, path: str) -> None:
        """Compare every loaded tensor against the file on disk, and refuse to run if any differ.

        THIS GUARD EXISTS BECAUSE IT ALREADY COST A FULL STAGE-1 RUN. Under transformers 5.3.0.dev0
        (the `audio_reasoning` env) `WhisperVQEncoder.from_pretrained` silently loads only 66 of the
        249 tensors -- `codebook.weight`, `conv1.*` and `conv2.*` among the 183 left at RANDOM INIT.
        There is no error, no missing-keys warning, and the progress bar cheerfully reads
        "Loading weights: 249/249". Under transformers 4.48.2 (`phi4`) all 249 load correctly. The
        repo's modeling code predates the 5.x loader, so its key mapping is not honoured.

        Nothing downstream catches this. The tower still transforms audio, so features still vary
        with the input; the measurement returned a plausible cos(tone,noise)=0.777 on the
        random tower and stage 1 trained to a plausible-looking 0.579 avg expert accuracy. Only a
        cross-env comparison exposed it -- the same clip quantised to codes that agreed 0.0% of the
        time. Same failure family as `tied-lm-head-trap`: every surface check passes.

        Checked by VALUE against the safetensors file, not by key presence -- key presence was
        exactly what looked fine.
        """
        import glob
        import os

        from safetensors.torch import load_file

        files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
        if not files:
            raise RuntimeError(f"[glm4voice] no safetensors under {path}; cannot verify the tower")
        sd = self.encoder.state_dict()
        disk_n = bad = 0
        for f in files:
            for k, v in load_file(f).items():
                if k not in sd:
                    continue
                disk_n += 1
                if not torch.equal(v.float(), sd[k].float()):
                    bad += 1
        if bad:
            import transformers
            raise RuntimeError(
                f"[glm4voice] {bad}/{disk_n} tower tensors DO NOT match the checkpoint on disk -- "
                f"from_pretrained left them at random init under transformers "
                f"{transformers.__version__}. Run this backbone under the `phi4` env "
                f"(transformers 4.48.2), where all {disk_n} load. Refusing to train on a random "
                f"tower; see GLM4VoiceAudioBackbone._assert_weights_loaded.")
        print(f"[glm4voice] weight check PASSED: {disk_n}/{disk_n} tower tensors match the checkpoint")

    def train(self, mode: bool = True):
        """Keep the VQ encoder in eval mode no matter what the parent module does.

        Unique to this tower, and not cosmetic. `WhisperVQEncoder.forward` has an `if self.training:`
        branch that runs the codebook's EMA update -- and that branch calls
        `torch.distributed.all_reduce`, so under our single-process trainer stage 1 died on the first
        batch with "Default process group has not been initialized". The crash is the lucky outcome:
        under torchrun the same branch would have run happily and applied EMA updates to
        `codebook.weight`, mutating a tower every other backbone here holds fixed. requires_grad_(False)
        does NOT prevent that -- the update is an in-place assignment to `.data`, not a gradient step.
        """
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim == 3:
            audio = audio.squeeze(1)
        param = next(self.encoder.parameters())
        arrays = [row.detach().to(torch.float32).cpu().numpy() for row in audio]
        # `padding="longest"` + pad_to_multiple_of, NOT max_length: this encoder derives its own mask
        # from attention_mask and asserts the pooled mask matches the token grid, so a fixed 30 s pad
        # is not interchangeable here the way it is for the Whisper-style towers above.
        feats = self.feature_extractor(
            arrays, sampling_rate=16000, return_attention_mask=True, return_tensors="pt",
            padding="longest", pad_to_multiple_of=self._stride,
        )
        out = self.encoder(
            input_features=feats["input_features"].to(device=param.device, dtype=param.dtype),
            attention_mask=feats["attention_mask"].to(param.device),
            return_dict=True,
        )
        h = out.last_hidden_state.float()
        # TWO corrections, and the second one is load-bearing. See _offset().
        # (1) `embed_positions2`, which forward() adds after quantising. It is audio-INVARIANT, so
        #     removing it leaves exactly codebook(quantized_token_ids) -- the codec's information and
        #     nothing else, which is the cleanest statement of what this arm tests.
        # (2) the tower's response to silence, as Gemma-3n/Voxtral/Ultravox do.
        h = h - self.encoder.embed_positions2.weight[: h.shape[1]].float()
        return (h - self._offset()).contiguous()

    def _offset(self) -> torch.Tensor:
        """This tower's constant output pedestal, measured once as its response to silence.

        ⚠ THE FIRST VERSION OF THIS FILE SAID "do NOT subtract the silence response". That was
        measured on the RANDOM tower -- see `_assert_weights_loaded` -- and is WRONG. With the real
        weights loaded (transformers 4.48), the same measurement reports:

                        raw                     minus-silence
            tone/noise  +0.9994                 -0.0741
            tone/chirp  +0.9999                 +0.9012
            noise/chirp +0.9994                 -0.1373

        Raw, this tower is at the GEMMA-DEGENERATE pole: 0.9994 against Gemma's 1.0000, i.e. a tone,
        white noise and a chirp mean-pool to essentially the same vector and the adapters would have
        to cancel that direction before any discrimination begins. It is the worst raw tower of the
        set by a wide margin (Qwen2-Audio 0.458, Ultravox 0.583, AF3 0.624, Voxtral 0.990) -- which
        is unsurprising for a 175 bps single-codebook ASR-supervised quantiser: nearly all of a
        codebook vector's mass is the "this is speech-ish audio" direction shared by every entry.

        Subtracting silence restores a structure that is not merely better but CORRECTLY ORDERED:
        tone/chirp +0.90 (both tonal, should be high) >> tone/noise -0.07 ~= noise/chirp -0.14
        (should be low). A subtraction that only shrank numbers could be cosmetic; one that recovers
        the right ordering is doing real work. Post-fix this tower is now the BEST-separated of the
        set, not the worst -- the entire risk paragraph I previously wrote here was an artifact of
        183 random tensors.

        A FIXED reference rather than each clip's own time-mean, for the reason in
        `Gemma3nAudioBackbone._offset`: per-clip subtraction would zero clip-level DC, which is real
        information. Computed lazily so it runs on the GPU after `.to(device)`. Computed AFTER the
        `embed_positions2` removal so the two corrections compose rather than double-count the
        positional term.
        """
        if self._off is None:
            import numpy as np
            param = next(self.encoder.parameters())
            f = self.feature_extractor(
                [np.zeros(16000 * 10, dtype=np.float32)], sampling_rate=16000,
                return_attention_mask=True, return_tensors="pt",
                padding="longest", pad_to_multiple_of=self._stride,
            )
            ref = self.encoder(
                input_features=f["input_features"].to(device=param.device, dtype=param.dtype),
                attention_mask=f["attention_mask"].to(param.device),
                return_dict=True,
            ).last_hidden_state.float()
            ref = ref - self.encoder.embed_positions2.weight[: ref.shape[1]].float()
            self._off = ref.mean(1, keepdim=True)      # (1, 1, D), broadcasts over any frame count
        return self._off


class SharedBackboneAdapterExpert(nn.Module):
    def __init__(self, name: str, hidden_size: int, backbone_size: int, num_labels: int, dropout: float) -> None:
        super().__init__()
        self.name = name
        self.adapter = nn.Sequential(
            nn.Linear(backbone_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_size),
        )
        self.aux_head = build_aux_head(name, hidden_size, num_labels, dropout)
        self.init_info = {
            "expert": name,
            "requested_mode": "shared_backbone_adapters",
            "actual_mode": "shared_backbone_adapters",
            "backbone": "shared",
            "freeze_backbone": None,
        }

    def forward_features(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        adapted = self.adapter(features)
        return {"features": adapted, "aux_logits": self.aux_head(adapted)}



BACKBONES = {
    "qwen_audio": QwenAudioBackbone,
    "gemma3n": Gemma3nAudioBackbone,
    "af3": AF3AudioBackbone,
    "voxtral": VoxtralAudioBackbone,
    "ultravox": UltravoxAudioBackbone,
    "omni": OmniAudioBackbone,
    "glm4voice": GLM4VoiceAudioBackbone,
}


def build_shared_backbone(raw_config: dict[str, Any]) -> nn.Module:
    init_cfg = parse_expert_init(raw_config)
    if init_cfg.shared_backbone not in BACKBONES:
        raise ValueError(f"unknown shared_backbone {init_cfg.shared_backbone!r}; "
                         f"expected one of {sorted(BACKBONES)}")
    if not init_cfg.model_name_or_path:
        raise ValueError("moe.expert_init.model_name_or_path is required "
                         "(the checkpoint the audio encoder is lifted from)")
    return BACKBONES[init_cfg.shared_backbone](init_cfg.model_name_or_path, init_cfg.freeze_backbone)


def build_shared_adapter_expert(name: str, raw_config: dict[str, Any], backbone_size: int) -> SharedBackboneAdapterExpert:
    aux_labels = raw_config.get("aux_num_labels", {})
    return SharedBackboneAdapterExpert(
        name=name,
        hidden_size=int(raw_config.get("hidden_size", 1024)),
        backbone_size=int(backbone_size),
        num_labels=int(aux_labels.get(name, 2)),
        dropout=float(raw_config.get("dropout", 0.1)),
    )
