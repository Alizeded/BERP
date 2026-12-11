from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

from src.data.batch_layout import BatchLayout
from src.network.components.audio_layout import prepare_audio_features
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

    def forward(
        self,
        source: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        layout: BatchLayout | None = None,
    ) -> dict[str, Any]:
        """Encode both padded and packed audio using the same sequence geometry."""
        explicit_layout = layout is not None
        x, encoder_layout = prepare_audio_features(
            source,
            layout,
            padding_mask,
            self.feature_extractor,
            self.conv_feature_layers,
        )
        if self.feat_proj is not None:
            x = self.feat_proj(x)
        x = self.layer_norm(x)
        encoded = self.encoder(x, layout=encoder_layout)

        predictions: dict[str, torch.Tensor] = {}
        output_layout = encoder_layout
        if self.decoder_type == "parametric_predictor":
            first_predictor = self.predictors[self.targets[0]]
            assert isinstance(first_predictor, ParametricPredictor)
            lengths = tuple(
                first_predictor.compute_output_lengths(
                    encoder_layout.lengths()
                ).tolist()
            )
            width = int(
                first_predictor.compute_output_lengths(
                    torch.tensor([encoder_layout.max_seq_len])
                )[0]
            )
            if not any(lengths):
                raise ValueError(
                    "No utterance is long enough for the parametric predictor"
                )
            output_layout = BatchLayout(lengths, encoder_layout.packed, width)
            for target in self.targets:
                predictions[target] = self.predictors[target](encoded, encoder_layout)
        else:
            for target in self.targets:
                pred = self.predictors[target](encoded)
                if self.ch_out == 1:
                    pred = pred.squeeze(-1)
                predictions[target] = pred
        result = {
            "predictions": predictions,
            "padding_mask": output_layout.optional_padding_mask(encoded.device),
            "encoder_padding_mask": encoder_layout.optional_padding_mask(
                encoded.device
            ),
            "encoder_out": encoded,
        }
        if explicit_layout:
            result["layout"] = output_layout
            result["encoder_layout"] = encoder_layout
        return result
