import os
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Sampler, WeightedRandomSampler

from src.data.audio_features import build_feature_extractor, collate_audio_features
from src.data.reverb_dataset import ReverbSpeechDataset

CANONICAL_E2E_TARGETS: tuple[str, ...] = (
    "sti",
    "alcons",
    "tr",
    "edt",
    "c80",
    "c50",
    "d50",
    "ts",
    "volume",
    "dist_src",
)

DEFAULT_AUDIO_COLS: tuple[str, ...] = ("reverbSpeech", "realRecording")

DEFAULT_COLUMN_MAP: dict[str, tuple[str, ...]] = {
    "sti": ("STI", "sti"),
    "alcons": ("ALCONS", "ALcons", "alcons"),
    "tr": ("T60", "TR", "tr"),
    "edt": ("EDT", "edt"),
    "c80": ("C80", "c80"),
    "c50": ("C50", "c50"),
    "d50": ("D50", "d50"),
    "ts": ("TS", "Ts", "ts"),
    "volume": ("volume_log10", "volume"),
    "dist_src": ("distRcv", "dist_src"),
    "Th": ("Th", "Th_unitary"),
    "Tt": ("Tt",),
}

_STAGE_TO_SPLITS: dict[str | None, tuple[str, ...]] = {
    None: ("train", "val", "test", "predict"),
    "fit": ("train", "val"),
    "validate": ("val",),
    "test": ("test",),
    "predict": ("test", "predict"),
}


def _resolve_audio_column(
    columns: Sequence[str],
    audio_col: str | None,
    manifest_path: str,
) -> str:
    column_set = set(columns)
    if audio_col is not None:
        if audio_col not in column_set:
            raise KeyError(
                f"Configured audio_col {audio_col!r} not found in {manifest_path}. "
                f"Available columns: {list(columns)}"
            )
        return audio_col

    for candidate in DEFAULT_AUDIO_COLS:
        if candidate in column_set:
            return candidate

    raise KeyError(
        f"No audio column matching {DEFAULT_AUDIO_COLS} found in {manifest_path}. "
        f"Available columns: {list(columns)}"
    )


def _resolve_target_column(
    columns: Sequence[str],
    target: str,
    split: str,
    column_map: Mapping[str, str | Mapping[str, str]] | None,
    manifest_path: str,
) -> str:
    column_set = set(columns)
    if column_map and target in column_map:
        override = column_map[target]
        if isinstance(override, Mapping):
            if split in override:
                col = str(override[split])
                if col not in column_set:
                    raise KeyError(
                        f"Configured column {col!r} for target {target!r} (split {split!r}) "
                        f"not found in {manifest_path}. Available columns: {list(columns)}"
                    )
                return col
        else:
            col = str(override)
            if col not in column_set:
                raise KeyError(
                    f"Configured column {col!r} for target {target!r} "
                    f"not found in {manifest_path}. Available columns: {list(columns)}"
                )
            return col

    candidates = DEFAULT_COLUMN_MAP.get(target, (target,))
    for candidate in candidates:
        if candidate in column_set:
            return candidate

    raise KeyError(
        f"No column found for target {target!r} (split {split!r}) in {manifest_path}. "
        f"Tried {candidates}; available columns: {list(columns)}"
    )


class ReverbSpeechDataModule(LightningDataModule):
    """Unified, lazy-loading, schema-driven DataModule for reverberant speech tasks."""

    def __init__(
        self,
        sources: Sequence[Mapping[str, Any]],
        targets: Sequence[str] = CANONICAL_E2E_TARGETS,
        feat_type: str | None = "mfcc",
        sample_rate: int = 16000,
        n_fft: int = 1024,
        n_bins: int = 128,
        hop_length: int = 256,
        max_sample_len: int = 320000,
        norm_amplitude: bool = True,
        normalization: bool = True,
        weighted_sampling: bool = False,
        replacement: bool = False,
        batch_size: int = 24,
        shuffle: bool = True,
        num_workers: int | None = (os.cpu_count() or 1) - 1,
        pin_memory: bool = False,
    ) -> None:
        super().__init__()
        if not sources:
            raise ValueError("sources must contain at least one source specification")
        if not targets:
            raise ValueError("targets must contain at least one target name")
        for idx, source in enumerate(sources):
            if "data_dir" not in source or "manifests" not in source:
                raise ValueError(
                    f"Source at index {idx} must define 'data_dir' and 'manifests'"
                )
            if not isinstance(source["manifests"], Mapping):
                raise ValueError(f"Source 'manifests' at index {idx} must be a mapping")

        self.save_hyperparameters(logger=False)

        resolved_workers = 0 if num_workers is None else int(num_workers)
        if self.hparams["num_workers"] is None:
            self.hparams["num_workers"] = 0

        self.sources = list(sources)
        self.targets = tuple(targets)
        self.feat_type = feat_type
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.n_bins = n_bins
        self.hop_length = hop_length
        self.max_sample_len = max_sample_len
        self.norm_amplitude = norm_amplitude
        self.normalization = normalization
        self.weighted_sampling = weighted_sampling
        self.replacement = replacement
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_workers = resolved_workers
        self.pin_memory = pin_memory

        self.feature_extractor = build_feature_extractor(
            feat_type=feat_type,
            sample_rate=sample_rate,
            n_fft=n_fft,
            n_bins=n_bins,
            hop_length=hop_length,
        )

        self.data_train: ReverbSpeechDataset | None = None
        self.data_val: ReverbSpeechDataset | None = None
        self.data_test: ReverbSpeechDataset | None = None
        self.data_predict: ReverbSpeechDataset | None = None
        self.train_domains: list[int] = []

    def _has_split(self, split: str) -> bool:
        return any(split in source["manifests"] for source in self.sources)

    def _load_split(
        self, split: str
    ) -> tuple[list[str], dict[str, list[float]], list[int]]:
        audio_paths: list[str] = []
        labels: dict[str, list[float]] = {target: [] for target in self.targets}
        domains: list[int] = []

        for source in self.sources:
            manifests = source["manifests"]
            if split not in manifests:
                continue

            data_dir = str(source["data_dir"])
            audio_subdir = str(source.get("audio_subdir", ""))
            audio_root = (
                os.path.join(data_dir, audio_subdir) if audio_subdir else data_dir
            )
            manifest_path = os.path.join(data_dir, str(manifests[split]))
            if not os.path.isfile(manifest_path):
                raise FileNotFoundError(
                    f"Manifest CSV not found for split {split!r}: {manifest_path}"
                )

            df = pd.read_csv(manifest_path)
            columns = [str(col) for col in df.columns]
            audio_col = _resolve_audio_column(
                columns=columns,
                audio_col=source.get("audio_col"),
                manifest_path=manifest_path,
            )
            domain_id = int(source.get("domain_id", 0))
            column_map = source.get("column_map")

            rel_paths = [str(p) for p in df[audio_col].tolist()]
            audio_paths.extend(os.path.join(audio_root, rel) for rel in rel_paths)
            domains.extend([domain_id] * len(rel_paths))

            for target in self.targets:
                target_col = _resolve_target_column(
                    columns=columns,
                    target=target,
                    split=split,
                    column_map=column_map,
                    manifest_path=manifest_path,
                )
                labels[target].extend(df[target_col].astype(float).tolist())

        return audio_paths, labels, domains

    def _build_dataset(self, split: str) -> tuple[ReverbSpeechDataset, list[int]]:
        audio_paths, labels, domains = self._load_split(split)
        dataset = ReverbSpeechDataset(
            audio_paths=audio_paths,
            labels=labels,
            feature_extractor=self.feature_extractor,
            norm_amplitude=self.norm_amplitude,
            normalization=self.normalization,
        )
        return dataset, domains

    def setup(self, stage: str | None = None) -> None:
        """Lazily load configured manifest splits for the requested Lightning stage."""
        if stage not in _STAGE_TO_SPLITS:
            raise ValueError(f"Unsupported stage: {stage!r}")

        for split in _STAGE_TO_SPLITS[stage]:
            if not self._has_split(split):
                continue
            if split == "train" and self.data_train is None:
                self.data_train, self.train_domains = self._build_dataset("train")
            elif split == "val" and self.data_val is None:
                self.data_val, _ = self._build_dataset("val")
            elif split == "test" and self.data_test is None:
                self.data_test, _ = self._build_dataset("test")
            elif split == "predict" and self.data_predict is None:
                self.data_predict, _ = self._build_dataset("predict")

    def collate_fn(self, batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """Pad/crop a batch of audio features and stack canonical target tensors."""
        sources = [sample["feat"] for sample in batch]
        collated_feats, padding_mask = collate_audio_features(
            sources=sources,
            max_sample_len=self.max_sample_len,
            hop_length=self.hop_length,
            has_feature_extractor=self.feature_extractor is not None,
        )
        groundtruth = {
            target: torch.stack([sample["targets"][target] for sample in batch])
            for target in self.targets
        }
        return {
            "net_input": {
                "source": collated_feats,
                "padding_mask": padding_mask,
            },
            "groundtruth": groundtruth,
        }

    def _make_dataloader(
        self,
        dataset: ReverbSpeechDataset,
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
            sampler=sampler,
            shuffle=shuffle if sampler is None else False,
        )

    def train_dataloader(self) -> DataLoader[dict[str, Any]]:
        if self.data_train is None:
            raise RuntimeError(
                "Train dataset is not initialized; call setup('fit') and configure a 'train' manifest."
            )

        sampler: WeightedRandomSampler | None = None
        if self.weighted_sampling and len(set(self.train_domains)) > 1:
            counts = Counter(self.train_domains)
            weights = [1.0 / counts[domain_id] for domain_id in self.train_domains]
            sampler = WeightedRandomSampler(
                weights=weights,
                num_samples=len(weights),
                replacement=self.replacement,
            )

        return self._make_dataloader(
            self.data_train,
            shuffle=self.shuffle if sampler is None else False,
            sampler=sampler,
        )

    def val_dataloader(self) -> DataLoader[dict[str, Any]]:
        if self.data_val is None:
            raise RuntimeError(
                "Validation dataset is not initialized; call setup('fit'|'validate') and configure a 'val' manifest."
            )
        return self._make_dataloader(self.data_val, shuffle=False)

    def test_dataloader(self) -> DataLoader[dict[str, Any]]:
        if self.data_test is None:
            raise RuntimeError(
                "Test dataset is not initialized; call setup('test') and configure a 'test' manifest."
            )
        return self._make_dataloader(self.data_test, shuffle=False)

    def predict_dataloader(self) -> DataLoader[dict[str, Any]]:
        dataset = self.data_predict if self.data_predict is not None else self.data_test
        if dataset is None:
            raise RuntimeError(
                "Predict dataset is not initialized; call setup('predict'|'test') and configure a 'predict' or 'test' manifest."
            )
        return self._make_dataloader(dataset, shuffle=False)
