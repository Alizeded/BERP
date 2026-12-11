import os
from collections.abc import Mapping, Sequence
from functools import partial
from math import ceil
from typing import Any

import pandas as pd
import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Sampler

from src.data.audio_features import build_feature_extractor
from src.data.collators import collate_audio, collate_sequences
from src.data.components.mixed_speech_dataset import MixedSpeechDataset
from src.training.lightning import evaluation_sampler, train_batch_sampler
from src.training.samplers import BatchingConfig

_STAGE_TO_SPLITS: dict[str | None, tuple[str, ...]] = {
    None: ("train", "val", "test"),
    "fit": ("train", "val"),
    "validate": ("val",),
    "test": ("test",),
    "predict": ("test",),
}


class MixedSpeechDataModule(LightningDataModule):
    """`LightningDataModule` for mixed reverberant speech speaker-count estimation."""

    def __init__(
        self,
        raw_path: str,
        test_path: str,
        label_path: str,
        label_test_path: str,
        data_dir: str = "data/mixed_speech",
        batch_size: int = 20,
        shuffle: bool = True,
        feat_type: str | None = "gammatone",
        n_fft: int = 1024,
        n_bins: int = 128,
        hop_length: int = 256,
        max_sample_len: int = 320000,
        sample_rate: int = 16000,
        uniform_train: bool = True,
        uniform_test: bool = False,
        num_workers: int | None = (os.cpu_count() or 1) - 1,
        pin_memory: bool = False,
        batching: Mapping[str, Any] | None = None,
        collation: str = "padded",
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        resolved_workers = 0 if num_workers is None else int(num_workers)
        if self.hparams["num_workers"] is None:
            self.hparams["num_workers"] = 0

        self.data_dir = data_dir
        self.raw_dir = os.path.join(data_dir, raw_path)
        self.test_dir = os.path.join(data_dir, test_path)
        self.label_dir = os.path.join(data_dir, label_path)
        self.label_test_dir = os.path.join(data_dir, label_test_path)

        self.batch_size = batch_size
        self.shuffle = shuffle
        self.max_sample_len = max_sample_len
        self.clip_length = hop_length
        self.uniform_train = uniform_train
        self.uniform_test = uniform_test
        self.num_workers = resolved_workers
        self.pin_memory = pin_memory
        self.batching = BatchingConfig(**dict(batching or {}))
        if collation not in ("padded", "packed"):
            raise ValueError(f"Unknown collation mode: {collation}")
        self.packed = collation == "packed"

        self.feature_extractor = build_feature_extractor(
            feat_type=feat_type,
            sample_rate=sample_rate,
            n_fft=n_fft,
            n_bins=n_bins,
            hop_length=hop_length,
        )

        self.mixed_speech_train: list[str] = []
        self.mixed_speech_val: list[str] = []
        self.mixed_speech_test: list[str] = []
        self.label_train: list[str] = []
        self.label_val: list[str] = []
        self.label_test: list[str] = []

        self.data_train: MixedSpeechDataset | None = None
        self.data_val: MixedSpeechDataset | None = None
        self.data_test: MixedSpeechDataset | None = None

    def _read_split_manifest(self, split: str) -> tuple[list[str], list[str]]:
        if split == "train":
            manifest_name = (
                "train_manifest_uniform.csv"
                if self.uniform_train
                else "train_manifest.csv"
            )
            audio_dir, label_dir = self.raw_dir, self.label_dir
        elif split == "val":
            manifest_name = (
                "val_manifest_uniform.csv" if self.uniform_train else "val_manifest.csv"
            )
            audio_dir, label_dir = self.raw_dir, self.label_dir
        elif split == "test":
            manifest_name = (
                "test_manifest_uniform.csv"
                if self.uniform_test
                else "test_manifest.csv"
            )
            audio_dir, label_dir = self.test_dir, self.label_test_dir
        else:
            raise ValueError(f"Unsupported split: {split!r}")

        manifest_path = os.path.join(self.data_dir, manifest_name)
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(
                f"Required manifest CSV not found for split {split!r}: {manifest_path}"
            )

        manifest_df = pd.read_csv(manifest_path)
        audio_paths = [
            os.path.join(audio_dir, str(path))
            for path in manifest_df["mixed_speech"].tolist()
        ]
        label_paths = [
            os.path.join(label_dir, str(path))
            for path in manifest_df["mixed_speech_label"].tolist()
        ]
        return audio_paths, label_paths

    def setup(self, stage: str | None = None) -> None:
        """Lazily load configured manifest splits for the requested Lightning stage."""
        if stage not in _STAGE_TO_SPLITS:
            raise ValueError(f"Unsupported stage: {stage!r}")

        for split in _STAGE_TO_SPLITS[stage]:
            if split == "train" and self.data_train is None:
                self.mixed_speech_train, self.label_train = self._read_split_manifest(
                    "train"
                )
                self.data_train = MixedSpeechDataset(
                    feat=self.mixed_speech_train,
                    label=self.label_train,
                    feature_extractor=self.feature_extractor,
                    max_sample_len=self.max_sample_len,
                    hop_length=self.clip_length,
                )
            elif split == "val" and self.data_val is None:
                self.mixed_speech_val, self.label_val = self._read_split_manifest("val")
                self.data_val = MixedSpeechDataset(
                    feat=self.mixed_speech_val,
                    label=self.label_val,
                    feature_extractor=self.feature_extractor,
                    max_sample_len=self.max_sample_len,
                    hop_length=self.clip_length,
                )
            elif split == "test" and self.data_test is None:
                self.mixed_speech_test, self.label_test = self._read_split_manifest(
                    "test"
                )
                self.data_test = MixedSpeechDataset(
                    feat=self.mixed_speech_test,
                    label=self.label_test,
                    feature_extractor=self.feature_extractor,
                    max_sample_len=self.max_sample_len,
                    hop_length=self.clip_length,
                )

    def downsample_frame(self, x: torch.Tensor, frame_len: int = 256) -> torch.Tensor:
        frame_num = ceil(x.shape[-1] / frame_len)
        frame_aggregated = torch.zeros(frame_num, dtype=torch.long)
        for n in range(frame_num):
            if n != frame_num - 1:
                frame = (
                    x[n * frame_len : (n + 1) * frame_len].float().mean().round().int()
                )
            else:
                frame = x[n * frame_len].int()
            frame_aggregated[n] = frame
        return frame_aggregated

    def collate_fn(
        self, batch: Sequence[dict[str, Any]], *, dynamic_batch: bool = False
    ) -> dict[str, Any]:
        sources = [sample["feat"] for sample in batch]
        labels = [
            self.downsample_frame(sample["label"], self.clip_length) for sample in batch
        ]

        collated_sources, layout = collate_audio(
            sources=sources,
            max_sample_len=self.max_sample_len,
            hop_length=self.clip_length,
            has_feature_extractor=self.feature_extractor is not None,
            packed=self.packed,
        )
        collated_labels, target_layout = collate_sequences(
            labels,
            max_length=ceil(self.max_sample_len / self.clip_length),
            packed=self.packed,
        )

        return {
            "dynamic_batch": dynamic_batch,
            "groundtruth": {
                "target": collated_labels,
                "target_padding_mask": None
                if target_layout.packed
                else target_layout.padding_mask(),
                "target_layout": target_layout,
            },
            "net_input": {
                "source": collated_sources,
                "padding_mask": None if layout.packed else layout.padding_mask(),
                "layout": layout,
            },
        }

    def _make_dataloader(
        self,
        dataset: MixedSpeechDataset,
        *,
        shuffle: bool,
        sampler: Sampler[int] | None = None,
    ) -> DataLoader[dict[str, Any]]:
        return DataLoader(
            dataset=dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
            pin_memory=self.pin_memory,
            shuffle=shuffle if sampler is None else False,
            sampler=sampler,
        )

    def train_dataloader(self) -> DataLoader[dict[str, Any]]:
        if self.data_train is None:
            raise RuntimeError(
                "Train dataset is not initialized; call setup('fit') first."
            )
        if self.batching.dynamic:
            return DataLoader(
                self.data_train,
                batch_sampler=train_batch_sampler(
                    self.data_train.sizes,
                    self.batching,
                    batch_size=self.batch_size,
                    packed=self.packed,
                    shuffle=self.shuffle,
                    trainer=self.trainer,
                ),
                collate_fn=partial(self.collate_fn, dynamic_batch=True),
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
            )
        return self._make_dataloader(self.data_train, shuffle=self.shuffle)

    def val_dataloader(self) -> DataLoader[dict[str, Any]]:
        if self.data_val is None:
            raise RuntimeError(
                "Validation dataset is not initialized; call setup('fit'|'validate') first."
            )
        return self._make_dataloader(
            self.data_val,
            shuffle=False,
            sampler=evaluation_sampler(self.data_val, self.batching, self.trainer),
        )

    def test_dataloader(self) -> DataLoader[dict[str, Any]]:
        if self.data_test is None:
            raise RuntimeError(
                "Test dataset is not initialized; call setup('test') first."
            )
        return self._make_dataloader(
            self.data_test,
            shuffle=False,
            sampler=evaluation_sampler(self.data_test, self.batching, self.trainer),
        )

    def predict_dataloader(self) -> DataLoader[dict[str, Any]]:
        if self.data_test is None:
            raise RuntimeError(
                "Predict dataset is not initialized; call setup('predict'|'test') first."
            )
        return self._make_dataloader(
            self.data_test,
            shuffle=False,
            sampler=evaluation_sampler(
                self.data_test, self.batching, self.trainer, predict=True
            ),
        )
