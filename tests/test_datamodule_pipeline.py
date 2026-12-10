from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch
from torch.utils.data import WeightedRandomSampler

from src.data.mixed_speech_datamodule import MixedSpeechDataModule
from src.data.reverb_datamodule import CANONICAL_E2E_TARGETS, ReverbSpeechDataModule


def test_reverb_datamodule_lazy_init_and_idempotent_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reverb_corpus_factory: Callable[..., dict[str, Any]],
) -> None:
    """__init__ performs zero disk reads and repeated setup('fit') is idempotent."""
    read_csv_calls = 0
    orig_read_csv = pd.read_csv

    def _counting_read_csv(*args: Any, **kwargs: Any) -> Any:
        nonlocal read_csv_calls
        read_csv_calls += 1
        return orig_read_csv(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", _counting_read_csv)

    # Construct before corpus manifests exist on disk
    corpus_root = tmp_path / "corpus"
    placeholder_sources = [
        {
            "data_dir": str(corpus_root / "noiseReverbSpeech"),
            "audio_subdir": "speech.data",
            "manifests": {
                "train": "train_manifest.csv",
                "val": "val_manifest.csv",
                "test": "test_manifest.csv",
            },
            "domain_id": 0,
        }
    ]
    dm = ReverbSpeechDataModule(
        sources=placeholder_sources,
        targets=("sti", "tr", "volume", "dist_src"),
        feat_type="mfcc",
        n_bins=32,
        batch_size=2,
        num_workers=0,
    )
    assert read_csv_calls == 0
    assert dm.data_train is None
    assert dm.data_val is None
    assert dm.data_test is None
    assert dm.data_predict is None

    reverb_corpus_factory(corpus_root, num_syn_train=3, num_real_train=0, num_val=2)
    dm.setup("fit")
    assert read_csv_calls == 2
    train_ds = dm.data_train
    val_ds = dm.data_val
    assert train_ds is not None and len(train_ds) == 3
    assert val_ds is not None and len(val_ds) == 2

    # Repeated setup("fit") should be a no-op
    dm.setup("fit")
    assert read_csv_calls == 2
    assert dm.data_train is train_ds
    assert dm.data_val is val_ds


def test_reverb_datamodule_header_translation_and_column_map(
    tmp_path: Path,
    reverb_corpus_factory: Callable[..., dict[str, Any]],
) -> None:
    """External headers map to canonical keys and per-split column_map overrides apply."""
    corpus = reverb_corpus_factory(
        tmp_path, num_syn_train=2, num_real_train=2, num_val=2, num_test=2
    )
    syn_dir = Path(corpus["syn_dir"])
    for split, col_name, custom_val in (
        ("train", "custom_tr_train", 1.25),
        ("val", "custom_tr_val", 2.75),
    ):
        csv_path = syn_dir / f"{split}_manifest.csv"
        df = pd.read_csv(csv_path)
        df[col_name] = custom_val
        df.to_csv(csv_path, index=False)

    sources = [
        {
            "data_dir": str(syn_dir),
            "audio_subdir": "speech.data",
            "manifests": {
                "train": "train_manifest.csv",
                "val": "val_manifest.csv",
                "test": "test_manifest.csv",
            },
            "domain_id": 0,
            "column_map": {
                "tr": {"train": "custom_tr_train", "val": "custom_tr_val"},
            },
        }
    ]
    dm = ReverbSpeechDataModule(
        sources=sources,
        targets=CANONICAL_E2E_TARGETS,
        feat_type="mfcc",
        n_bins=32,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )
    dm.setup()

    train_batch = next(iter(dm.train_dataloader()))
    val_batch = next(iter(dm.val_dataloader()))
    test_batch = next(iter(dm.test_dataloader()))

    assert set(train_batch["groundtruth"].keys()) == set(CANONICAL_E2E_TARGETS)
    assert torch.allclose(train_batch["groundtruth"]["tr"], torch.tensor([1.25, 1.25]))
    assert torch.allclose(val_batch["groundtruth"]["tr"], torch.tensor([2.75, 2.75]))
    # Test split falls back to DEFAULT_COLUMN_MAP ("T60" -> "tr")
    assert torch.allclose(test_batch["groundtruth"]["tr"], torch.tensor([0.70, 0.75]))
    assert train_batch["net_input"]["source"].shape[:2] == (2, 32)
    assert train_batch["net_input"]["padding_mask"].shape[0] == 2
    # Shorter second utterance in batch gets padded tail marked True
    assert not train_batch["net_input"]["padding_mask"][0].any()
    assert train_batch["net_input"]["padding_mask"][1].any()


def test_reverb_datamodule_dynamic_weighted_sampler(
    tmp_path: Path,
    reverb_corpus_factory: Callable[..., dict[str, Any]],
) -> None:
    """WeightedRandomSampler weights balance unequal domain counts dynamically."""
    corpus = reverb_corpus_factory(
        tmp_path, num_syn_train=6, num_real_train=2, num_val=2, num_test=2
    )
    dm = ReverbSpeechDataModule(
        sources=corpus["sources_mixreal"],
        targets=("sti", "tr"),
        feat_type="mfcc",
        n_bins=32,
        weighted_sampling=True,
        batch_size=4,
        num_workers=0,
    )
    dm.setup("fit")

    loader = dm.train_dataloader()
    assert isinstance(loader.sampler, WeightedRandomSampler)
    weights = list(loader.sampler.weights)
    assert len(weights) == 8
    assert dm.train_domains == [0] * 6 + [1] * 2
    assert all(pytest.approx(1.0 / 6.0) == w for w in weights[:6])
    assert all(pytest.approx(1.0 / 2.0) == w for w in weights[6:])


def test_reverb_datamodule_baseline_vs_berp_normalization(
    tmp_path: Path,
    reverb_corpus_factory: Callable[..., dict[str, Any]],
) -> None:
    """norm_amplitude=False/normalization=False preserves waveform scale vs True/True."""
    corpus = reverb_corpus_factory(
        tmp_path,
        num_syn_train=2,
        num_real_train=0,
        sample_lengths=(16000, 16000),
        amplitude=0.25,
    )

    dm_raw = ReverbSpeechDataModule(
        sources=corpus["sources_syn"],
        targets=("tr",),
        feat_type="waveform",
        norm_amplitude=False,
        normalization=False,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )
    dm_norm = ReverbSpeechDataModule(
        sources=corpus["sources_syn"],
        targets=("tr",),
        feat_type="waveform",
        norm_amplitude=True,
        normalization=True,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )
    dm_raw.setup("fit")
    dm_norm.setup("fit")

    raw_wave = next(iter(dm_raw.train_dataloader()))["net_input"]["source"]
    norm_wave = next(iter(dm_norm.train_dataloader()))["net_input"]["source"]

    assert raw_wave.abs().max().item() <= 0.26
    assert abs(norm_wave[0].mean().item()) < 1e-4
    assert pytest.approx(1.0, abs=1e-3) == norm_wave[0].std(unbiased=False).item()


def test_mixed_speech_datamodule_pipeline(
    tmp_path: Path,
    mixed_corpus_factory: Callable[..., Path],
) -> None:
    """MixedSpeechDataModule loads WAV + .pt frame labels and produces aligned batches."""
    data_dir = mixed_corpus_factory(
        tmp_path, num_samples=2, sample_lengths=(16000, 12800), num_classes=4
    )
    dm = MixedSpeechDataModule(
        raw_path="mixed_speech_uniform.data/reverb_mixed",
        test_path="mixed_speech.data/reverb_mixed",
        label_path="mixed_speech_label_uniform.data",
        label_test_path="mixed_speech_label.data",
        data_dir=str(data_dir),
        batch_size=2,
        shuffle=False,
        feat_type="mfcc",
        n_bins=32,
        hop_length=256,
        max_sample_len=16000,
        num_workers=0,
        pin_memory=False,
    )
    assert dm.data_train is None and dm.data_val is None and dm.data_test is None

    dm.setup("fit")
    assert dm.data_train is not None and len(dm.data_train) == 2
    assert dm.data_val is not None and len(dm.data_val) == 2
    assert dm.data_test is None

    dm.setup("test")
    assert dm.data_test is not None and len(dm.data_test) == 2

    train_batch = next(iter(dm.train_dataloader()))
    test_batch = next(iter(dm.test_dataloader()))
    for batch in (train_batch, test_batch):
        source = batch["net_input"]["source"]
        src_mask = batch["net_input"]["padding_mask"]
        target = batch["groundtruth"]["target"]
        tgt_mask = batch["groundtruth"]["target_padding_mask"]

        assert source.shape[0] == 2 and source.shape[1] == 32
        assert src_mask.shape == (2, source.shape[2])
        assert target.shape[0] == 2 and target.dtype == torch.long
        assert tgt_mask.shape == target.shape
        assert not tgt_mask[0].any()
        assert tgt_mask[1].any()
