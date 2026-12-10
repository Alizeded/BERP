import os

import pandas as pd
import soundfile as sf
import torch
import torchaudio


def load_audio(filepath: str | os.PathLike[str]) -> tuple[torch.Tensor, int]:
    """Load an audio file as a float32 tensor with shape (channels, time)."""
    try:
        return torchaudio.load(filepath)
    except ImportError:
        # torchaudio >= 2.9 delegates load() exclusively to optional torchcodec;
        # fall back to soundfile when torchcodec is absent.
        data, sr = sf.read(filepath, dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), int(sr)


def resample_to_16k(
    audio: torch.Tensor, fs: int, target_fs: int = 16000
) -> tuple[torch.Tensor, int]:
    """Resample audio tensor to target_fs if needed."""
    if fs != target_fs:
        audio = torchaudio.transforms.Resample(fs, target_fs)(audio)
        fs = target_fs
    return audio, fs


def save_wav_pcm16(
    filepath: str, audio: torch.Tensor, sample_rate: int = 16000
) -> None:
    """Save audio tensor as a 16-bit PCM WAV file, ensuring parent directory exists."""
    parent = os.path.dirname(filepath)
    if parent:
        os.makedirs(parent, exist_ok=True)
    try:
        torchaudio.save(
            filepath,
            audio,
            sample_rate=sample_rate,
            bits_per_sample=16,
            encoding="PCM_S",
        )
    except ImportError:
        # torchaudio >= 2.9 delegates save() exclusively to optional torchcodec;
        # fall back to soundfile PCM_16 when torchcodec is absent.
        data = audio.detach().cpu().float().numpy()
        if data.ndim == 2:
            data = data.T
        sf.write(filepath, data, sample_rate, subtype="PCM_16")


def save_manifest_csv(df: pd.DataFrame, csv_path: str, csv_savemode: str = "w") -> None:
    """Write or append a manifest DataFrame to CSV."""
    parent = os.path.dirname(csv_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if csv_savemode == "w":
        df.to_csv(csv_path, mode="w", index=False)
    elif csv_savemode == "a":
        df.to_csv(csv_path, mode="a", index=False, header=False)
    else:
        raise ValueError(f"Unsupported csv_savemode: {csv_savemode!r}")
