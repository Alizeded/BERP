from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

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

    def _get_feat_extract_output_lengths(
        self, input_lengths: torch.Tensor
    ) -> torch.Tensor:
        """Compute the output sequence lengths of the convolutional prenet."""

        def _conv_out_length(
            input_length: torch.Tensor, kernel_size: int, stride: int
        ) -> torch.Tensor:
            return torch.floor((input_length - kernel_size) / stride + 1)

        for layer in self.conv_feature_layers:
            input_lengths = _conv_out_length(
                input_lengths,
                layer[1],
                layer[2],
            )

        return input_lengths.to(torch.long)

    def forward(
        self, source: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor | None]:
        """Encode audio features and predict frame-level occupancy logits."""
        if self.feature_extractor is not None:
            features = self.feature_extractor(source)
        else:
            features = source

        x = features.permute(0, 2, 1)  # [batch, ch_in, len] -> [batch, len, ch_in]

        if self.feat_proj is not None:
            x = self.feat_proj(x)

        x = self.layer_norm(x)

        if (
            padding_mask is not None
            and padding_mask.any()
            and self.feature_extractor is not None
        ):
            input_lengths = (1 - padding_mask.long()).sum(-1)
            output_lengths = self._get_feat_extract_output_lengths(input_lengths)

            new_mask = torch.zeros(x.shape[:2], dtype=x.dtype, device=x.device)
            new_mask[
                (
                    torch.arange(new_mask.shape[0], device=new_mask.device),
                    output_lengths - 1,
                )
            ] = 1
            padding_mask = (1 - new_mask.flip([-1]).cumsum(-1).flip([-1])).bool()

        if padding_mask is not None and not padding_mask.any():
            padding_mask = None

        x = self.encoder(x, padding_mask)
        x = self.classifier(x)

        return {"logits": x, "padding_mask": padding_mask}

    def get_logits(self, net_output: dict[str, torch.Tensor | None]) -> torch.Tensor:
        """Mask out padded positions by forcing class-0 logits on padded frames."""
        logits = net_output["logits"]
        assert logits is not None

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

            logits[padding_mask] = masking_tensor.type_as(logits)

        return logits

    def get_normalized_probs(
        self, net_output: dict[str, torch.Tensor | None], log_prob: bool
    ) -> torch.Tensor:
        """Compute softmax or log-softmax class probabilities from network outputs."""
        logits = self.get_logits(net_output)

        if log_prob:
            return F.log_softmax(logits.float(), dim=-1)
        return F.softmax(logits.float(), dim=-1)
