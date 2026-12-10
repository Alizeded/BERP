import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp")

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import rootutils
import torch
from hydra.core.global_hydra import GlobalHydra

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.preprocessing.corpora._io import save_wav_pcm16  # noqa: E402


@pytest.fixture(autouse=True)
def clear_global_hydra() -> Iterator[None]:
    """Ensure Hydra singleton state never leaks across test cases."""
    GlobalHydra.instance().clear()
    yield
    GlobalHydra.instance().clear()


def make_sine_wave(
    length_samples: int = 16000,
    sample_rate: int = 16000,
    amplitude: float = 0.25,
    freq_hz: float = 220.0,
) -> torch.Tensor:
    """Create a deterministic mono waveform tensor of shape ``(1, length_samples)``."""
    t = torch.arange(length_samples, dtype=torch.float32) / float(sample_rate)
    wave = amplitude * torch.sin(2.0 * torch.pi * freq_hz * t)
    return wave.unsqueeze(0)


@pytest.fixture
def reverb_corpus_factory() -> Callable[..., dict[str, Any]]:
    """Build synthetic and/or real reverb speech WAV + CSV fixtures under a directory."""

    def _build(
        root: Path,
        *,
        num_syn_train: int = 4,
        num_real_train: int = 2,
        num_val: int = 2,
        num_test: int = 2,
        sample_lengths: tuple[int, ...] = (16000, 12800),
        sample_rate: int = 16000,
        amplitude: float = 0.25,
    ) -> dict[str, Any]:
        def _write_split(
            base_dir: Path,
            audio_subdir: str,
            audio_col: str,
            manifest_rel: str,
            count: int,
            prefix: str,
            offset: float,
        ) -> Path:
            audio_dir = base_dir / audio_subdir
            audio_dir.mkdir(parents=True, exist_ok=True)
            rows: list[dict[str, Any]] = []
            for idx in range(count):
                length = sample_lengths[idx % len(sample_lengths)]
                wav_name = f"{prefix}_{idx}.wav"
                wav = make_sine_wave(
                    length_samples=length,
                    sample_rate=sample_rate,
                    amplitude=amplitude,
                    freq_hz=220.0 + 30.0 * idx,
                )
                save_wav_pcm16(str(audio_dir / wav_name), wav, sample_rate=sample_rate)
                val_shift = offset + 0.05 * idx
                rows.append(
                    {
                        audio_col: wav_name,
                        "STI": round(0.65 + 0.02 * idx, 4),
                        "ALCONS": round(5.0 + 0.5 * idx, 4),
                        "T60": round(0.5 + val_shift, 4),
                        "EDT": round(0.45 + val_shift, 4),
                        "C80": round(4.0 + 0.3 * idx, 4),
                        "C50": round(2.0 + 0.2 * idx, 4),
                        "D50": round(0.55 + 0.03 * idx, 4),
                        "TS": round(0.06 + 0.01 * idx, 4),
                        "volume_log10": round(2.1 + 0.1 * idx, 4),
                        "distRcv": round(1.5 + 0.25 * idx, 4),
                        "Th": round(0.02 + 0.005 * idx, 4),
                        "Tt": round(0.5 + val_shift, 4),
                    }
                )
            manifest_path = base_dir / manifest_rel
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(manifest_path, index=False)
            return manifest_path

        syn_dir = root / "noiseReverbSpeech"
        real_dir = root / "realSpeech"

        _write_split(
            syn_dir,
            "speech.data",
            "reverbSpeech",
            "train_manifest.csv",
            num_syn_train,
            "syn_tr",
            0.0,
        )
        _write_split(
            syn_dir,
            "speech.data",
            "reverbSpeech",
            "val_manifest.csv",
            num_val,
            "syn_val",
            0.1,
        )
        _write_split(
            syn_dir,
            "speech.data",
            "reverbSpeech",
            "test_manifest.csv",
            num_test,
            "syn_te",
            0.2,
        )

        if num_real_train > 0:
            _write_split(
                real_dir,
                "real_audio.data",
                "realRecording",
                "real_audio.metadata/train_manifest.csv",
                num_real_train,
                "real_tr",
                0.3,
            )
            _write_split(
                real_dir,
                "real_audio.data",
                "realRecording",
                "real_audio.metadata/val_manifest.csv",
                num_val,
                "real_val",
                0.35,
            )
            _write_split(
                real_dir,
                "real_audio.data",
                "realRecording",
                "real_audio.metadata/test_manifest.csv",
                num_test,
                "real_te",
                0.4,
            )

        return {
            "syn_dir": str(syn_dir),
            "real_dir": str(real_dir),
            "sources_syn": [
                {
                    "data_dir": str(syn_dir),
                    "audio_subdir": "speech.data",
                    "manifests": {
                        "train": "train_manifest.csv",
                        "val": "val_manifest.csv",
                        "test": "test_manifest.csv",
                    },
                    "domain_id": 0,
                }
            ],
            "sources_mixreal": [
                {
                    "data_dir": str(syn_dir),
                    "audio_subdir": "speech.data",
                    "manifests": {
                        "train": "train_manifest.csv",
                        "val": "val_manifest.csv",
                        "test": "test_manifest.csv",
                    },
                    "domain_id": 0,
                },
                {
                    "data_dir": str(real_dir),
                    "audio_subdir": "real_audio.data",
                    "manifests": {
                        "train": "real_audio.metadata/train_manifest.csv",
                        "val": "real_audio.metadata/val_manifest.csv",
                        "test": "real_audio.metadata/test_manifest.csv",
                    },
                    "domain_id": 1,
                },
            ],
        }

    return _build


@pytest.fixture
def mixed_corpus_factory() -> Callable[..., Path]:
    """Build a synthetic MixedSpeechDataModule directory with WAVs and .pt labels."""

    def _build(
        root: Path,
        *,
        num_samples: int = 2,
        sample_lengths: tuple[int, ...] = (16000, 12800),
        sample_rate: int = 16000,
        num_classes: int = 4,
    ) -> Path:
        data_dir = root / "mixed_speech_noise"
        raw_dir = data_dir / "mixed_speech_uniform.data/reverb_mixed"
        test_dir = data_dir / "mixed_speech.data/reverb_mixed"
        label_dir = data_dir / "mixed_speech_label_uniform.data"
        label_test_dir = data_dir / "mixed_speech_label.data"

        for d in (raw_dir, test_dir, label_dir, label_test_dir):
            d.mkdir(parents=True, exist_ok=True)

        def _populate(
            manifest_name: str, audio_out: Path, lbl_out: Path, tag: str
        ) -> None:
            rows: list[dict[str, Any]] = []
            for idx in range(num_samples):
                length = sample_lengths[idx % len(sample_lengths)]
                wav_name = f"{tag}_{idx}.wav"
                lbl_name = f"{tag}_{idx}.pt"
                wav = make_sine_wave(
                    length_samples=length,
                    sample_rate=sample_rate,
                    amplitude=0.4,
                    freq_hz=260.0 + 40.0 * idx,
                )
                save_wav_pcm16(str(audio_out / wav_name), wav, sample_rate=sample_rate)
                # Frame-level integer class labels matching raw waveform length
                labels = torch.arange(length, dtype=torch.long) % num_classes
                torch.save(labels.unsqueeze(0), lbl_out / lbl_name)
                rows.append(
                    {
                        "mixed_speech": wav_name,
                        "mixed_speech_label": lbl_name,
                        "numOcc": num_classes - 1,
                    }
                )
            pd.DataFrame(rows).to_csv(data_dir / manifest_name, index=False)

        _populate("train_manifest_uniform.csv", raw_dir, label_dir, "tr")
        _populate("val_manifest_uniform.csv", raw_dir, label_dir, "va")
        _populate("test_manifest.csv", test_dir, label_test_dir, "te")
        return data_dir

    return _build
