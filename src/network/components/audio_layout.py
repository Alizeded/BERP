"""Shared audio geometry for the room and occupancy encoders."""

from collections.abc import Sequence

from torch import Tensor, nn

from src.data.batch_layout import BatchLayout

DEFAULT_CONV_FEATURE_LAYERS: tuple[tuple[int, int, int], ...] = (
    (512, 10, 4),
    (512, 3, 2),
    (512, 3, 2),
    (512, 3, 2),
    (512, 3, 2),
    (512, 2, 2),
    (512, 2, 2),
)


def conv_lengths(
    lengths: tuple[int, ...],
    kernel_size: int,
    stride: int,
    padding: int = 0,
    dilation: int = 1,
) -> tuple[int, ...]:
    return tuple(
        max(0, (n + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1)
        for n in lengths
    )


def prepare_audio_features(
    source: Tensor,
    layout: BatchLayout | None,
    padding_mask: Tensor | None,
    feature_extractor: nn.Module | None,
    conv_feature_layers: Sequence[Sequence[int]],
) -> tuple[Tensor, BatchLayout]:
    """Convert legacy channel-first or packed audio to encoder layout."""
    if layout is None:
        layout = BatchLayout.from_padding_mask(
            padding_mask, source.shape[0], source.shape[-1]
        )
    if feature_extractor is None:
        return (source if layout.packed else source.transpose(1, 2)), layout

    # The waveform convolution never sees concatenated utterances.
    lengths = layout.seq_lens
    for _, kernel, stride in conv_feature_layers:
        lengths = conv_lengths(lengths, int(kernel), int(stride))
    if not any(lengths):
        raise ValueError(
            "No utterance is long enough for the waveform convolutional prenet"
        )
    raw = layout.zero_padding(layout.to_padded(source))
    features = feature_extractor(raw).transpose(1, 2)
    output_layout = BatchLayout(lengths, layout.packed, features.shape[1])
    return output_layout.from_padded(features), output_layout
