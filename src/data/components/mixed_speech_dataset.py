from collections.abc import Sequence
from functools import cached_property
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import Dataset

from src.data.audio_features import (
    audio_feature_length,
    audio_num_samples,
    load_audio,
    post_process_features,
)


class MixedSpeechDataset(Dataset[dict[str, Any]]):
    """Dataset loading mixed reverberant speech waveforms and framewise activity labels."""

    def __init__(
        self,
        feat: Sequence[str],
        label: Sequence[str],
        feature_extractor: nn.Module | None = None,
        normalization: bool = False,
        max_sample_len: int = 320000,
        hop_length: int = 256,
    ) -> None:
        super().__init__()
        if len(feat) != len(label):
            raise ValueError(
                f"Feature count ({len(feat)}) must match label count ({len(label)})"
            )
        self.feat = list(feat)
        self.label = list(label)
        self.feature_extractor = feature_extractor
        self.normalization = normalization
        self.max_sample_len = max_sample_len
        self.hop_length = hop_length

    def __len__(self) -> int:
        return len(self.feat)

    @cached_property
    def sizes(self) -> tuple[int, ...]:
        """Length metadata for dynamic batching, respecting frame label truncation."""
        lengths = []
        for path, label_path in zip(self.feat, self.label, strict=True):
            label = torch.load(label_path, weights_only=True, map_location="cpu")
            lengths.append(
                audio_feature_length(
                    min(audio_num_samples(path), label.shape[-1]),
                    max_sample_len=self.max_sample_len,
                    hop_length=self.hop_length,
                    has_feature_extractor=self.feature_extractor is not None,
                )
            )
        return tuple(lengths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        feat, _ = load_audio(self.feat[idx])
        feat = (
            feat.squeeze(0) if feat.dim() == 2 and feat.size(0) == 1 else feat.squeeze()
        )

        label = torch.load(self.label[idx], weights_only=True)
        label = (
            label.squeeze(0)
            if label.dim() == 2 and label.size(0) == 1
            else label.squeeze()
        )

        feat = feat[: label.shape[-1]]

        if self.feature_extractor is not None:
            with torch.no_grad():
                feat = self.feature_extractor(feat).squeeze(0)

        feat = post_process_features(
            feat,
            self.feature_extractor,
            normalization=self.normalization,
        )

        return {
            "feat": feat,
            "label": label,
        }
