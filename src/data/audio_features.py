import os
from collections.abc import Sequence
from math import ceil

import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from nnAudio.features.gammatone import Gammatonegram
from nnAudio.features.mel import MFCC, MelSpectrogram
from nnAudio.features.stft import STFT


def build_feature_extractor(
    feat_type: str | None,
    sample_rate: int = 16000,
    n_fft: int = 1024,
    n_bins: int = 128,
    hop_length: int = 256,
) -> nn.Module | None:
    """Build an nnAudio feature extractor module or return ``None`` for raw waveforms."""
    if feat_type is None:
        return None

    normalized = feat_type.lower()
    if normalized in ("waveform", "raw"):
        return None
    if normalized == "gammatone":
        return Gammatonegram(
            sr=sample_rate,
            n_fft=n_fft,
            n_bins=n_bins,
            hop_length=hop_length,
            power=1.0,
            verbose=False,
        )
    if normalized == "mel":
        return MelSpectrogram(
            sr=sample_rate,
            n_fft=n_fft,
            n_mels=n_bins,
            hop_length=hop_length,
            power=1.0,
            verbose=False,
        )
    if normalized == "mfcc":
        return MFCC(
            sr=sample_rate,
            n_mfcc=n_bins,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_bins,
            power=1.0,
            verbose=False,
        )
    if normalized == "spectrogram":
        return STFT(
            sr=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            freq_bins=n_bins,
            output_format="Magnitude",
            verbose=False,
        )
    raise ValueError(f"Unsupported feature type: {feat_type!r}")


def post_process_features(
    feat: torch.Tensor,
    feature_extractor: nn.Module | None,
    normalization: bool = True,
) -> torch.Tensor:
    """Apply dB log scaling for spectral features or optional layer norm for waveforms."""
    if feature_extractor is not None:
        if isinstance(feature_extractor, (Gammatonegram, MelSpectrogram, STFT)):
            return 20 * (feat + 1e-8).log10()
        return feat

    if normalization:
        return F.layer_norm(feat, normalized_shape=feat.shape)
    return feat


def crop_to_max_size(
    tensor: torch.Tensor,
    target_size: int,
    time_dim: int = -1,
) -> torch.Tensor:
    """Crop ``tensor`` from index 0 to ``target_size`` along ``time_dim``."""
    if target_size < 0:
        raise ValueError(f"target_size must be non-negative, got {target_size}")

    dim = time_dim if time_dim >= 0 else tensor.dim() + time_dim
    if tensor.size(dim) <= target_size:
        return tensor
    return tensor.narrow(dim, 0, target_size)


def load_audio(path: str | os.PathLike[str]) -> tuple[torch.Tensor, int]:
    """Load an audio file as a ``float32`` tensor with shape ``(channels, time)``."""
    try:
        return torchaudio.load(path)
    except ImportError:
        # torchaudio >= 2.9 delegates load() exclusively to optional torchcodec;
        # fall back to soundfile when torchcodec is absent.
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), int(sr)


def collate_padded_sequences(
    sequences: Sequence[torch.Tensor],
    max_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad or crop a batch of 1D/2D sequences along their trailing time axis."""
    if not sequences:
        raise ValueError("Cannot collate an empty batch")

    sizes = [seq.shape[-1] for seq in sequences]
    target_size = min(max(sizes), max_length)

    collated = sequences[0].new_zeros(
        (len(sequences), *sequences[0].shape[:-1], target_size)
    )
    padding_mask = torch.zeros(
        (len(sequences), target_size),
        dtype=torch.bool,
        device=sequences[0].device,
    )

    for i, (seq, size) in enumerate(zip(sequences, sizes, strict=True)):
        if size < target_size:
            collated[i, ..., :size] = seq
            padding_mask[i, size:] = True
        elif size == target_size:
            collated[i] = seq
        else:
            collated[i] = crop_to_max_size(seq, target_size, time_dim=-1)

    return collated, padding_mask


def collate_audio_features(
    sources: Sequence[torch.Tensor],
    max_sample_len: int,
    hop_length: int,
    has_feature_extractor: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collate waveform ``[T]`` or spectral ``[C, T]`` tensors with boolean padding mask."""
    max_length = (
        ceil(max_sample_len / hop_length) if has_feature_extractor else max_sample_len
    )
    return collate_padded_sequences(sources, max_length=max_length)
