from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

try:
    import torchaudio
except Exception:  # pragma: no cover
    torchaudio = None


@dataclass
class AudioPreprocessConfig:
    sample_rate: int = 16000
    max_duration_seconds: float = 30.0
    crop_mode_train: str = "random"
    crop_mode_eval: str = "center"
    normalize_peak: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AudioPreprocessConfig":
        return cls(
            sample_rate=int(data.get("sample_rate", 16000)),
            max_duration_seconds=float(data.get("max_duration_seconds", 30.0)),
            crop_mode_train=str(data.get("crop_mode_train", "random")),
            crop_mode_eval=str(data.get("crop_mode_eval", "center")),
            normalize_peak=bool(data.get("normalize_peak", True)),
        )


@dataclass
class AudioTensor:
    waveform: Any
    sample_rate: int
    num_samples: int
    duration: float


def require_audio_stack() -> None:
    if torch is None:
        raise ImportError(
            "PyTorch is required for audio preprocessing; see requirements.txt."
        )
    if torchaudio is None:
        raise ImportError(
            "torchaudio is required by the Stage 1 audio preprocessing pipeline."
        )


def load_and_preprocess_audio(
    audio_path: str | Path,
    config: AudioPreprocessConfig,
    crop_mode: str = "center",
) -> AudioTensor:
    require_audio_stack()
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    waveform, sample_rate = torchaudio.load(str(path))
    waveform = to_mono(waveform)
    if sample_rate != config.sample_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, config.sample_rate)
        sample_rate = config.sample_rate
    waveform = crop_or_pad(
        waveform,
        target_num_samples=int(round(config.max_duration_seconds * config.sample_rate)),
        crop_mode=crop_mode,
    )
    if config.normalize_peak:
        waveform = peak_normalize(waveform)
    num_samples = int(waveform.shape[-1])
    return AudioTensor(
        waveform=waveform,
        sample_rate=sample_rate,
        num_samples=num_samples,
        duration=num_samples / float(sample_rate),
    )


def to_mono(waveform: Any) -> Any:
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.shape[0] == 1:
        return waveform
    return waveform.mean(dim=0, keepdim=True)


def crop_or_pad(waveform: Any, target_num_samples: int, crop_mode: str) -> Any:
    if target_num_samples <= 0:
        return waveform
    current = waveform.shape[-1]
    if current == target_num_samples:
        return waveform
    if current < target_num_samples:
        pad = target_num_samples - current
        return torch.nn.functional.pad(waveform, (0, pad))
    if crop_mode == "random":
        start = int(torch.randint(0, current - target_num_samples + 1, (1,)).item())
    elif crop_mode == "center":
        start = (current - target_num_samples) // 2
    else:
        raise ValueError(f"Unknown crop mode {crop_mode!r}; expected 'random' or 'center'")
    return waveform[..., start : start + target_num_samples]


def peak_normalize(waveform: Any, eps: float = 1.0e-8) -> Any:
    peak = waveform.abs().amax()
    if bool(peak > eps):
        return waveform / peak.clamp_min(eps)
    return waveform



def load_audio_tensor(
    audio_path: str,
    config: AudioPreprocessConfig,
    cache: dict[str, Any] | None = None,
) -> Any:
    """Centre-cropped evaluation waveform, memoised by path."""
    if cache is not None and audio_path in cache:
        return cache[audio_path]
    waveform = load_eval_audio(audio_path, config).detach().cpu()
    if cache is not None:
        cache[audio_path] = waveform
    return waveform


def load_eval_audio(audio_path: str, config: AudioPreprocessConfig) -> Any:
    """Centre crop taken at read time, so long files are never fully decoded."""
    require_audio_stack()
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    info = torchaudio.info(str(path))
    frame_offset, num_frames = 0, -1
    if (
        config.crop_mode_eval == "center"
        and config.max_duration_seconds > 0
        and int(getattr(info, "num_frames", 0)) > 0
        and int(getattr(info, "sample_rate", 0)) > 0
    ):
        target = int(round(config.max_duration_seconds * int(info.sample_rate)))
        if target > 0 and int(info.num_frames) > target:
            frame_offset = (int(info.num_frames) - target) // 2
            num_frames = target
    waveform, sample_rate = torchaudio.load(str(path), frame_offset=frame_offset, num_frames=num_frames)
    waveform = to_mono(waveform)
    if sample_rate != config.sample_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, config.sample_rate)
    waveform = crop_or_pad(
        waveform,
        target_num_samples=int(round(config.max_duration_seconds * config.sample_rate)),
        crop_mode=config.crop_mode_eval,
    )
    if config.normalize_peak:
        waveform = peak_normalize(waveform)
    return waveform
