from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import Dataset

from src.data.audio_features import load_audio, post_process_features


class MixedSpeechDataset(Dataset[dict[str, Any]]):
    """Dataset loading mixed reverberant speech waveforms and framewise activity labels."""

    def __init__(
        self,
        feat: Sequence[str],
        label: Sequence[str],
        feature_extractor: nn.Module | None = None,
        normalization: bool = False,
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

    def __len__(self) -> int:
        return len(self.feat)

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
