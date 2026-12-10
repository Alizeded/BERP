import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.obtain_rap import annotate_split_rap
from src.preprocessing.corpora._io import save_wav_pcm16
from src.preprocessing.speech_synthesis import mix_speech
from src.preprocessing.synthesizer import (
    synthesize_mixed_occupancy_speech,
    synthesize_recorded_rir_speech,
)
from src.utils.AcousticParameterUtils import (
    AcousticParameterAnalyzer,
    RIRestT60,
    RIRestThTt,
    SparseStochasticIRModel,
)
from src.utils.iqr_method import filter_by_quartiles
from tests.conftest import make_sine_wave

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_exponential_rir(t60: float = 0.6, fs: int = 16000) -> torch.Tensor:
    duration_sec = max(1.5, 2.5 * t60)
    t = torch.arange(int(duration_sec * fs), dtype=torch.float32) / float(fs)
    return torch.exp(-6.91 * t / t60)


def test_acoustic_parameter_analyzer_canonical_keys_and_bounds() -> None:
    """AcousticParameterAnalyzer produces finite canonical metrics within physical bounds."""
    fs = 16000
    t60 = 0.6
    rir = _make_exponential_rir(t60=t60, fs=fs)
    analyzer = AcousticParameterAnalyzer()

    metrics = analyzer.analyze(rir, sample_rate=fs)
    expected_keys = {"sti", "alcons", "tr", "edt", "c80", "c50", "d50", "ts"}
    assert set(metrics.keys()) == expected_keys
    for key, val in metrics.items():
        assert isinstance(val, float), f"{key} is not float"
        assert math.isfinite(val), f"{key} is non-finite: {val}"

    assert 0.0 <= metrics["sti"] <= 1.0
    assert metrics["alcons"] > 0.0
    assert 0.0 < metrics["tr"] < 2.0
    assert abs(metrics["tr"] - t60) < 0.05
    assert metrics["edt"] > 0.0
    assert 0.0 <= metrics["d50"] <= 100.0
    assert metrics["ts"] > 0.0

    # numpy array input and __call__ match Tensor output
    np_metrics = analyzer(rir.numpy(), sample_rate=fs)
    for key in expected_keys:
        assert pytest.approx(metrics[key], rel=1e-5) == np_metrics[key]

    with pytest.raises(ValueError):
        analyzer.analyze(rir.unsqueeze(0), sample_rate=fs)
    with pytest.raises(ValueError):
        analyzer.analyze(torch.empty(0), sample_rate=fs)
    with pytest.raises(ValueError):
        analyzer.analyze(rir, sample_rate=0)


def test_rir_est_t60_and_th_tt_canonical_location() -> None:
    """RIRestT60/RIRestThTt live solely in AcousticParameterUtils and support both opMod modes."""
    assert importlib.util.find_spec("src.preprocessing.rir_decay") is None

    fs = 16000
    t60 = 0.6
    rir = _make_exponential_rir(t60=t60, fs=fs)

    rt = RIRestT60(rir, fs, opMod=False)
    assert isinstance(rt, torch.Tensor)
    assert abs(float(rt.item()) - t60) < 0.05

    rt_op, edc, fittedline = RIRestT60(rir, fs, opMod=True)
    assert torch.isclose(rt_op, rt)
    assert edc.shape == fittedline.shape
    assert edc.ndim == 1 and edc.numel() == rir.numel() - 1

    th, tt, gain = RIRestThTt(rir, fs, opMod=False)
    assert torch.isfinite(th) and th >= 0.0
    assert abs(float(tt.item()) - t60) < 0.05
    assert gain > 0.0

    th2, tt2, gain2, eh, eh_fit = RIRestThTt(rir, fs, opMod=True)
    assert torch.isclose(th2, th)
    assert torch.isclose(tt2, tt)
    assert torch.isclose(gain2, gain)
    assert eh.shape == rir.shape
    assert eh_fit.shape == rir.shape


def test_sparse_stochastic_ir_model_and_iqr_filter() -> None:
    """SparseStochasticIRModel is deterministic by seed and filter_by_quartiles drops outliers."""
    model_a = SparseStochasticIRModel(
        Ti=0.03, Td=0.6, volume=120.0, mu_Th=0.0399, fs=16000, seed=42
    )
    model_b = SparseStochasticIRModel(
        Ti=0.03, Td=0.6, volume=120.0, mu_Th=0.0399, fs=16000, seed=42
    )
    rir_a = model_a()
    rir_b = model_b()
    assert isinstance(rir_a, torch.Tensor) and isinstance(rir_b, torch.Tensor)
    assert rir_a.ndim == 1 and rir_a.numel() > 0
    assert torch.isfinite(rir_a).all()
    assert torch.equal(rir_a, rir_b)

    model_verbose = SparseStochasticIRModel(
        Ti=0.03, Td=0.6, volume=120.0, mu_Th=0.0399, fs=16000, seed=42, verbose=True
    )
    rir_v, env_v = model_verbose()
    assert rir_v.shape == env_v.shape

    arr = np.array([1.0, 1.05, 0.95, 1.02, 0.98, 100.0])
    filtered, mask = filter_by_quartiles(arr)
    assert mask.tolist() == [True, True, True, True, True, False]
    assert np.allclose(filtered, arr[:5])


def test_mix_speech_and_synthesizer_end_to_end_offline(tmp_path: Path) -> None:
    """mix_speech and synthesizer pipelines run cleanly on tiny tmp_path WAVs and CSVs."""
    fs = 16000
    speech_dir = tmp_path / "speech"
    mask_dir = tmp_path / "masks"
    speech_dir.mkdir()
    mask_dir.mkdir()

    speech_rows = []
    for idx in range(2):
        wav_path = speech_dir / f"utt_{idx}.wav"
        length = 4000
        save_wav_pcm16(
            str(wav_path),
            make_sine_wave(
                length_samples=length, sample_rate=fs, freq_hz=300 + idx * 50
            ),
            sample_rate=fs,
        )
        torch.save(torch.ones(1, length, dtype=torch.int8), mask_dir / f"utt_{idx}.pt")
        speech_rows.append({"filename": str(wav_path), "length": length})
    speech_df = pd.DataFrame(speech_rows)

    # Zero-occupancy returns silent 10s tensor & sentinel info
    zero_occ = pd.Series({"rir_volume": 100.0, "num_occ": 0})
    zero_wav, zero_lbl, zero_info = mix_speech(
        zero_occ, speech_df, mask_dir=str(mask_dir)
    )
    assert zero_wav.shape == (1, 10 * fs)
    assert zero_lbl.dtype == torch.int8 and int(zero_lbl.max().item()) == 0
    assert zero_info == [0, 0, 0, 0]

    # Multi-speaker mixture
    two_occ = pd.Series({"rir_volume": 100.0, "num_occ": 2})
    mixed_wav, mixed_lbl, mixed_info = mix_speech(
        two_occ, speech_df, mask_dir=str(mask_dir)
    )
    assert (
        mixed_wav.ndim == 2 and mixed_wav.shape[0] == 1 and mixed_wav.shape[1] >= 4000
    )
    assert mixed_lbl.shape == mixed_wav.shape
    assert mixed_lbl.dtype == torch.int8
    assert 1 <= int(mixed_lbl.max().item()) <= 2
    assert len(mixed_info) == 2

    # Tiny RIR + noise fixtures for recorded-RIR & mixed-occupancy synthesizers
    rir_dir = tmp_path / "rir_data"
    noise_dir = tmp_path / "noise_data"
    rir_dir.mkdir()
    noise_dir.mkdir()

    rir_wave = _make_exponential_rir(t60=0.4, fs=fs)[:4000].unsqueeze(0)
    save_wav_pcm16(str(rir_dir / "rir_0.wav"), rir_wave, sample_rate=fs)
    save_wav_pcm16(str(rir_dir / "rir_1.wav"), rir_wave, sample_rate=fs)
    save_wav_pcm16(
        str(noise_dir / "noise_0.wav"),
        make_sine_wave(
            length_samples=4000, sample_rate=fs, amplitude=0.05, freq_hz=120.0
        ),
        sample_rate=fs,
    )

    rir_manifest_path = tmp_path / "rir_manifest.csv"
    pd.DataFrame(
        [
            {
                "RIR": "rir_0.wav",
                "Th_norm": 0.1,
                "Tt_norm": 0.2,
                "volume_log10_norm": 0.3,
                "Th": 0.02,
                "Tt": 0.4,
                "volume": "[5.0, 4.0, 3.0]",
                "distRcv": 1.5,
                "oriSrc": "[0.1, 0.0]",
            },
            {
                "RIR": "rir_1.wav",
                "Th_norm": 0.15,
                "Tt_norm": 0.25,
                "volume_log10_norm": 0.35,
                "Th": 0.03,
                "Tt": 0.5,
                "volume": "[6.0, 4.0, 3.0]",
                "distRcv": 2.0,
                "oriSrc": "[0.2, 0.0]",
            },
        ]
    ).to_csv(rir_manifest_path, index=False)

    noise_manifest_path = tmp_path / "noise_manifest.csv"
    pd.DataFrame([{"filename": "noise_0.wav"}]).to_csv(noise_manifest_path, index=False)

    speech_manifest_path = tmp_path / "speech_manifest.csv"
    speech_df.to_csv(speech_manifest_path, index=False)

    reverb_out = tmp_path / "reverb_out"
    reverb_meta = synthesize_recorded_rir_speech(
        speech_manifest_path=str(speech_manifest_path),
        rir_manifest_path=str(rir_manifest_path),
        rir_data_dir=str(rir_dir),
        noise_manifest_path=str(noise_manifest_path),
        noise_data_dir=str(noise_dir),
        output_dir=str(reverb_out),
        snr_levels=(10, 20),
        workers=1,
        seed=42,
    )
    assert len(reverb_meta) == 2
    assert (reverb_out / "reverbSpeech.metadata.csv").is_file()
    assert (reverb_out / "speech.data" / "reverbSpeech_No0.wav").is_file()
    assert (reverb_out / "speech_clean.data" / "clean_No1.wav").is_file()

    occ_manifest_path = tmp_path / "occ_manifest.csv"
    pd.DataFrame(
        [
            {"rir_volume": 100.0, "num_occ": 0},
            {"rir_volume": 100.0, "num_occ": 1},
        ]
    ).to_csv(occ_manifest_path, index=False)

    mixed_out = tmp_path / "mixed_out"
    reverb_df, clean_df = synthesize_mixed_occupancy_speech(
        with_noise=False,
        distribution="gmm",
        rir_manifest_path=str(rir_manifest_path),
        rir_data_dir=str(rir_dir),
        speech_manifest_path=str(speech_manifest_path),
        occupancy_manifest_path=str(occ_manifest_path),
        mask_dir=str(mask_dir),
        output_dir=str(mixed_out),
        early_cutoff_sec=0.01,
        workers=1,
        seed=42,
    )
    assert len(reverb_df) == 2 and len(clean_df) == 2
    assert (mixed_out / "reverb_mixed_speech_manifest.csv").is_file()
    assert (mixed_out / "mixed_speech_manifest.csv").is_file()
    assert (
        mixed_out / "mixed_speech.data" / "reverb_mixed" / "mixed_speech_No1.wav"
    ).is_file()
    assert (mixed_out / "mixed_speech_label.data" / "mixed_speech_No1.pt").is_file()
    assert (
        mixed_out / "mixed_speech.metadata" / "reverb_mixed_speech_No1_info.txt"
    ).is_file()


def test_obtain_rap_annotate_split_and_cli_help(tmp_path: Path) -> None:
    """annotate_split_rap writes normalized D50 [0,1] + T60 from Tt, and CLIs expose --help."""
    fs = 16000
    reverb_dir = tmp_path / "noiseReverbSpeech"
    rir_dir = tmp_path / "RIR_data"
    reverb_dir.mkdir()
    rir_dir.mkdir()

    rir = _make_exponential_rir(t60=0.6, fs=fs)
    save_wav_pcm16(str(rir_dir / "rir_0.wav"), rir.unsqueeze(0), sample_rate=fs)

    pd.DataFrame([{"RIR": "rir_0.wav", "Tt": 0.612}]).to_csv(
        reverb_dir / "test_manifest_RIR.csv", index=False
    )
    pd.DataFrame([{"reverbSpeech": "utt_0.wav"}]).to_csv(
        reverb_dir / "test_manifest.csv", index=False
    )

    analyzer = AcousticParameterAnalyzer()
    expected = analyzer.analyze(rir, sample_rate=fs)
    result_df = annotate_split_rap(
        reverb_dir=str(reverb_dir),
        rir_data_dir=str(rir_dir),
        split="test",
        analyzer=analyzer,
    )
    assert (reverb_dir / "test_manifest_alt.csv").is_file()
    row = result_df.iloc[0]
    assert pytest.approx(0.612, abs=1e-4) == float(row["T60"])
    assert 0.0 <= float(row["D50"]) <= 1.0
    assert pytest.approx(expected["d50"] / 100.0, abs=1e-3) == float(row["D50"])
    assert pytest.approx(expected["sti"], abs=1e-3) == float(row["STI"])

    for script_path in ("scripts/synthesize.py", "scripts/obtain_rap.py"):
        proc = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / script_path), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "usage:" in proc.stdout.lower()
