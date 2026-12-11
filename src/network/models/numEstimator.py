from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.batch_layout import BatchLayout
from src.network.components.audio_layout import prepare_audio_features
from src.network.components.conv_prenet import ConvFeatureExtractionModel
from src.network.components.room_feature_encoder import RoomFeatureEncoder


class NumOccEstimator(nn.Module):
    """Frame-level classifier for estimating the number of room occupants."""

    def __init__(
        self,
        ch_in: int,
        ch_out: int = 13,
        num_layers: int = 8,
        num_heads: int = 8,
        embed_dim: int = 512,
        ch_scale: int = 4,
        dropout_prob: float = 0.1,
        conv_feature_layers: Sequence[Sequence[int]] | None = None,
        feat_type: str = "gammatone",
    ) -> None:
        """Initialize the occupancy estimator.

        Args:
            ch_in: Input channel count (frequency bins or 1 for waveform).
            ch_out: Output class logit count.
            num_layers: Number of Conformer encoder layers.
            num_heads: Number of attention heads.
            embed_dim: Transformer hidden embedding dimension.
            ch_scale: Feed-forward expansion factor.
            dropout_prob: Dropout probability across prenet and encoder.
            conv_feature_layers: Conv prenet specification for waveform inputs.
            feat_type: Input feature representation (``waveform``, ``gammatone``,
                ``mel``, ``mfcc``, or ``spectrogram``).
        """
        if conv_feature_layers is None:
            conv_feature_layers = [
                (512, 10, 4),
                (512, 3, 2),
                (512, 3, 2),
                (512, 3, 2),
                (512, 3, 2),
                (512, 2, 2),
                (512, 2, 2),
            ]
        super().__init__()

        self.feature_extractor: ConvFeatureExtractionModel | None = None
        self.feat_proj: nn.Linear | None = None
        self.conv_feature_layers = conv_feature_layers

        if feat_type == "waveform":
            self.feature_extractor = ConvFeatureExtractionModel(
                conv_layers=conv_feature_layers,
                mode="layer_norm",
                dropout=dropout_prob,
                conv_bias=False,
            )
        elif feat_type in ("gammatone", "mel", "mfcc", "spectrogram"):
            self.feat_proj = nn.Linear(ch_in, embed_dim)
        else:
            raise ValueError(f"Feature type {feat_type} not supported")

        self.layer_norm = nn.LayerNorm(embed_dim)

        self.encoder = RoomFeatureEncoder(
            embed_dim=embed_dim,
            num_heads=num_heads,
            ch_scale=ch_scale,
            dropout=dropout_prob,
            num_layers=num_layers,
        )

        self.classifier = nn.Linear(embed_dim, ch_out)

    def forward(
        self,
        source: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        layout: BatchLayout | None = None,
    ) -> dict[str, Any]:
        """Classify frames in either layout; expose the output geometry."""
        explicit_layout = layout is not None
        x, output_layout = prepare_audio_features(
            source,
            layout,
            padding_mask,
            self.feature_extractor,
            self.conv_feature_layers,
        )
        if self.feat_proj is not None:
            x = self.feat_proj(x)
        x = self.layer_norm(x)
        x = self.encoder(x, layout=output_layout)
        result = {
            "logits": self.classifier(x),
            "padding_mask": output_layout.optional_padding_mask(x.device),
        }
        if explicit_layout:
            result["layout"] = output_layout
        return result

    def get_logits(self, net_output: dict[str, Any]) -> torch.Tensor:
        """Mask out padded positions by forcing class-0 logits on padded frames."""
        logits = net_output["logits"]
        assert logits is not None

        layout = net_output.get("layout")
        if isinstance(layout, BatchLayout) and layout.packed:
            logits = layout.unpack(logits)
            net_output["padding_mask"] = layout.as_padded().optional_padding_mask(
                logits.device
            )
        padding_mask = net_output["padding_mask"]
        if padding_mask is not None and padding_mask.any():
            number_of_classes = logits.size(-1)
            masking_tensor = torch.ones(
                number_of_classes, device=logits.device
            ) * float("-inf")
            masking_tensor[0] = 0

            if logits.size(1) > padding_mask.size(1):
                padding_mask = F.pad(padding_mask, (1, 0), value=False)
                net_output["padding_mask"] = padding_mask

            logits = torch.where(
                padding_mask.unsqueeze(-1), masking_tensor.type_as(logits), logits
            )

        return logits

    def get_normalized_probs(
        self, net_output: dict[str, Any], log_prob: bool
    ) -> torch.Tensor:
        """Compute softmax or log-softmax class probabilities from network outputs."""
        logits = self.get_logits(net_output)

        if log_prob:
            return F.log_softmax(logits.float(), dim=-1)
        return F.softmax(logits.float(), dim=-1)
