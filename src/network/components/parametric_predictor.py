import torch
import torch.nn as nn

from src.data.batch_layout import BatchLayout
from src.network.components.audio_layout import conv_lengths


class ConvLayerNorm(nn.Module):
    """Channel-first Layer Normalization module for 1D convolutional stacks."""

    def __init__(self, ch_out: int) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(ch_out, eps=1e-8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)  # [batch, ch, len] -> [batch, len, ch]
        x = self.layer_norm(x)
        x = x.permute(0, 2, 1)  # [batch, len, ch] -> [batch, ch, len]
        return x


class ParametricPredictor(nn.Module):
    """Convolutional predictor head for frame-level room parameter estimation."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 1,
        num_layers: int = 2,
        num_channels: int = 384,
        kernel_size: int = 3,
        dropout_prob: float = 0.5,
    ) -> None:
        super().__init__()
        self.conv = nn.ModuleList()
        for layer in range(num_layers):
            in_channels = in_dim if layer == 0 else num_channels
            if layer != 0 and layer != num_layers - 1:
                self.conv.append(
                    nn.Sequential(
                        nn.Conv1d(
                            in_channels,
                            num_channels,
                            kernel_size,
                            padding=(kernel_size - 1) // 2,
                        ),
                        nn.ReLU(),
                        ConvLayerNorm(num_channels),
                        nn.Dropout(dropout_prob),
                        nn.Conv1d(
                            num_channels,
                            num_channels,
                            kernel_size * 2 - 1,
                            stride=3,
                        ),
                        nn.ReLU(),
                        ConvLayerNorm(num_channels),
                        nn.Dropout(dropout_prob),
                    )
                )
            else:
                self.conv.append(
                    nn.Sequential(
                        nn.Conv1d(
                            in_channels,
                            num_channels,
                            kernel_size,
                            padding=(kernel_size - 1) // 2,
                        ),
                        nn.ReLU(),
                        ConvLayerNorm(num_channels),
                        nn.Dropout(dropout_prob),
                    )
                )

        self.linear = nn.Linear(num_channels, out_dim)

    def compute_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        """Compute per-sample sequence lengths after the conv predictor stack."""
        lengths = input_lengths.to(torch.long)
        for seq in self.conv:
            for mod in seq.modules():
                if isinstance(mod, nn.Conv1d):
                    k = (
                        mod.kernel_size[0]
                        if isinstance(mod.kernel_size, tuple)
                        else int(mod.kernel_size)
                    )
                    s = (
                        mod.stride[0]
                        if isinstance(mod.stride, tuple)
                        else int(mod.stride)
                    )
                    p = mod.padding[0] if isinstance(mod.padding, tuple) else 0
                    d = (
                        mod.dilation[0]
                        if isinstance(mod.dilation, tuple)
                        else int(mod.dilation)
                    )
                    lengths = (
                        torch.div(
                            lengths + 2 * p - d * (k - 1) - 1,
                            s,
                            rounding_mode="floor",
                        )
                        + 1
                    )
        return lengths.clamp(min=0)

    def compute_output_padding_mask(
        self, padding_mask: torch.Tensor | None, output_len: int
    ) -> torch.Tensor | None:
        """Downsample a ``[B, T_in]`` padding mask (``True`` = padded) to ``[B, output_len]``."""
        if padding_mask is None or not padding_mask.any():
            return None

        input_lengths = (~padding_mask.bool()).long().sum(dim=-1)
        output_lengths = self.compute_output_lengths(input_lengths).clamp(
            min=0, max=output_len
        )
        positions = torch.arange(output_len, device=padding_mask.device).unsqueeze(0)
        out_mask = positions >= output_lengths.unsqueeze(1)
        if not out_mask.any():
            return None
        return out_mask

    def forward(
        self, x: torch.Tensor, layout: BatchLayout | None = None
    ) -> torch.Tensor:
        """Predict in the input representation, isolating each temporal convolution."""
        if layout is None:
            x = x.transpose(1, 2)
            for layer in self.conv:
                x = layer(x)
            return self.linear(x.transpose(1, 2)).squeeze(-1)

        current = layout.as_padded()
        x = layout.to_padded(x)
        for layer in self.conv:
            for mod in layer.children():
                if isinstance(mod, nn.Conv1d):
                    assert isinstance(mod.padding, tuple)
                    x = mod(current.zero_padding(x).transpose(1, 2)).transpose(1, 2)
                    lengths = conv_lengths(
                        current.seq_lens,
                        mod.kernel_size[0],
                        mod.stride[0],
                        mod.padding[0],
                        mod.dilation[0],
                    )
                    current = BatchLayout(lengths, padded_width=x.shape[1])
                elif isinstance(mod, ConvLayerNorm):
                    x = mod(x.transpose(1, 2)).transpose(1, 2)
                else:
                    x = mod(x)
        result = self.linear(x).squeeze(-1)
        return current.pack(result) if layout.packed else current.zero_padding(result)
