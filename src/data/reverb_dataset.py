from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import Dataset

from src.data.audio_features import load_audio, post_process_features


class ReverbSpeechDataset(Dataset[dict[str, Any]]):
    """Dataset loading reverberant speech waveforms and canonical acoustic targets."""

    def __init__(
        self,
        audio_paths: Sequence[str],
        labels: Mapping[str, Sequence[float]],
        feature_extractor: nn.Module | None = None,
        norm_amplitude: bool = True,
        normalization: bool = True,
    ) -> None:
        super().__init__()
        num_samples = len(audio_paths)
        for target, values in labels.items():
            if len(values) != num_samples:
                raise ValueError(
                    f"Target {target!r} has {len(values)} labels, expected {num_samples}"
                )

        self.audio_paths = list(audio_paths)
        self.labels = {target: list(values) for target, values in labels.items()}
        self.feature_extractor = feature_extractor
        self.norm_amplitude = norm_amplitude
        self.normalization = normalization

    def __len__(self) -> int:
        return len(self.audio_paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        raw, _ = load_audio(self.audio_paths[idx])
        raw = raw.squeeze(0) if raw.dim() == 2 and raw.size(0) == 1 else raw.squeeze()

        if self.norm_amplitude:
            raw = raw / raw.abs().max(dim=-1, keepdim=True)[0].clamp_min(1e-12)

        if self.feature_extractor is not None:
            with torch.no_grad():
                feat = self.feature_extractor(raw).squeeze(0)
        else:
            feat = raw

        feat = post_process_features(
            feat,
            self.feature_extractor,
            normalization=self.normalization,
        )
        targets = {
            target: torch.tensor(values[idx], dtype=torch.float32)
            for target, values in self.labels.items()
        }
        return {"feat": feat, "targets": targets}
