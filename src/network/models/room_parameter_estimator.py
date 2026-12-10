from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

from src.network.components.conv_prenet import ConvFeatureExtractionModel
from src.network.components.parametric_predictor import ParametricPredictor
from src.network.components.room_feature_encoder import RoomFeatureEncoder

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

HYBRID_TARGETS: tuple[str, ...] = ("Th", "Tt", "volume", "dist_src")

SUPPORTED_FEAT_TYPES: tuple[str, ...] = (
    "waveform",
    "gammatone",
    "mel",
    "mfcc",
    "spectrogram",
)

DEFAULT_CONV_FEATURE_LAYERS: tuple[tuple[int, int, int], ...] = (
    (512, 10, 4),
    (512, 3, 2),
    (512, 3, 2),
    (512, 3, 2),
    (512, 3, 2),
    (512, 2, 2),
    (512, 2, 2),
)


class RoomParameterEstimator(nn.Module):
    """Unified Conformer-based estimator for BERP E2E, hybrid, and encoder-only tasks."""

    def __init__(
        self,
        targets: Sequence[str] = CANONICAL_E2E_TARGETS,
        ch_in: int = 128,
        ch_out: int = 1,
        num_layers: int = 8,
        num_heads: int = 8,
        embed_dim: int = 512,
        ch_scale: int = 4,
        dropout_prob: float = 0.1,
        conv_feature_layers: Sequence[Sequence[int]] = DEFAULT_CONV_FEATURE_LAYERS,
        feat_type: str = "gammatone",
        decoder_type: str = "parametric_predictor",
        num_layers_decoder: int = 3,
        num_channels_decoder: int = 384,
        kernel_size_decoder: int = 3,
        dropout_decoder: float = 0.5,
    ) -> None:
        super().__init__()

        self.targets = tuple(targets)
        if not self.targets:
            raise ValueError("targets must be non-empty.")

        if feat_type not in SUPPORTED_FEAT_TYPES:
            raise ValueError(
                f"Feature type {feat_type!r} not supported; expected one of {SUPPORTED_FEAT_TYPES}."
            )

        if decoder_type not in ("parametric_predictor", "linear"):
            raise ValueError(
                f"Decoder type {decoder_type!r} not supported; expected 'parametric_predictor' or 'linear'."
            )

        self.ch_in = ch_in
        self.ch_out = ch_out
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.ch_scale = ch_scale
        self.dropout_prob = dropout_prob
        self.conv_feature_layers = conv_feature_layers
        self.feat_type = feat_type
        self.decoder_type = decoder_type
        self.num_layers_decoder = num_layers_decoder
        self.num_channels_decoder = num_channels_decoder
        self.kernel_size_decoder = kernel_size_decoder
        self.dropout_decoder = dropout_decoder

        self.feature_extractor: ConvFeatureExtractionModel | None = None
        self.feat_proj: nn.Linear | None = None

        if feat_type == "waveform":
            self.feature_extractor = ConvFeatureExtractionModel(
                conv_layers=conv_feature_layers,
                mode="layer_norm",
                dropout=dropout_prob,
                conv_bias=False,
            )
        else:
            self.feat_proj = nn.Linear(ch_in, embed_dim)

        self.layer_norm = nn.LayerNorm(embed_dim)

        self.encoder = RoomFeatureEncoder(
            embed_dim=embed_dim,
            num_heads=num_heads,
            ch_scale=ch_scale,
            dropout=dropout_prob,
            num_layers=num_layers,
        )

        if decoder_type == "parametric_predictor":
            self.predictors = nn.ModuleDict(
                {
                    target: ParametricPredictor(
                        in_dim=embed_dim,
                        out_dim=ch_out,
                        num_layers=num_layers_decoder,
                        num_channels=num_channels_decoder,
                        kernel_size=kernel_size_decoder,
                        dropout_prob=dropout_decoder,
                    )
                    for target in self.targets
                }
            )
        else:
            self.predictors = nn.ModuleDict(
                {target: nn.Linear(embed_dim, ch_out) for target in self.targets}
            )

    def _get_feat_extract_output_lengths(
        self, input_lengths: torch.Tensor
    ) -> torch.Tensor:
        """Compute downsampled frame counts across the waveform conv prenet."""
        lengths = input_lengths.to(torch.long)
        for layer in self.conv_feature_layers:
            kernel_size = int(layer[1])
            stride = int(layer[2])
            lengths = (
                torch.div(lengths - kernel_size, stride, rounding_mode="floor") + 1
            )
        return lengths.clamp(min=0)

    def _compute_encoder_padding_mask(
        self, padding_mask: torch.Tensor | None, encoded_len: int
    ) -> torch.Tensor | None:
        if padding_mask is None or not padding_mask.any():
            return None

        if self.feature_extractor is None:
            return padding_mask.bool()

        input_lengths = (~padding_mask.bool()).long().sum(dim=-1)
        output_lengths = self._get_feat_extract_output_lengths(input_lengths).clamp(
            min=0, max=encoded_len
        )
        positions = torch.arange(encoded_len, device=padding_mask.device).unsqueeze(0)
        out_mask = positions >= output_lengths.unsqueeze(1)
        if not out_mask.any():
            return None
        return out_mask

    def forward(
        self, source: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> dict[str, Any]:
        """Encode audio inputs and predict per-target sequences."""
        if self.feature_extractor is not None:
            features = self.feature_extractor(source)
        else:
            features = source

        x = features.permute(0, 2, 1)  # [B, C, T_enc] -> [B, T_enc, C]

        if self.feat_proj is not None:
            x = self.feat_proj(x)

        x = self.layer_norm(x)

        encoder_padding_mask = self._compute_encoder_padding_mask(
            padding_mask, x.shape[1]
        )
        encoded = self.encoder(x, encoder_padding_mask)

        predictions: dict[str, torch.Tensor] = {}
        if self.decoder_type == "parametric_predictor":
            for target in self.targets:
                predictions[target] = self.predictors[target](encoded)
            first_predictor = self.predictors[self.targets[0]]
            assert isinstance(first_predictor, ParametricPredictor)
            output_len = predictions[self.targets[0]].shape[1]
            output_padding_mask = first_predictor.compute_output_padding_mask(
                encoder_padding_mask, output_len
            )
        else:
            for target in self.targets:
                pred = self.predictors[target](encoded)
                if self.ch_out == 1:
                    pred = pred.squeeze(-1)
                predictions[target] = pred
            output_padding_mask = encoder_padding_mask

        return {
            "predictions": predictions,
            "padding_mask": output_padding_mask,
            "encoder_padding_mask": encoder_padding_mask,
            "encoder_out": encoded,
        }
