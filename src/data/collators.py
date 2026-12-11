"""Collation with one sequence layout for both representations."""

from collections.abc import Sequence

import torch
from torch import Tensor

from src.data.batch_layout import BatchLayout


def collate_sequences(
    sequences: Sequence[Tensor], *, max_length: int, packed: bool = False
) -> tuple[Tensor, BatchLayout]:
    """Collate trailing-time audio/label tensors, clipping before padding or packing.

    Retain the legacy channel-first padded input convention. Packed input is
    time-major, with the same valid values and sequence order.
    """
    if not sequences or max_length <= 0:
        raise ValueError("Expected a nonempty batch and positive max_length")
    lengths = tuple(min(seq.shape[-1], max_length) for seq in sequences)
    if min(lengths) <= 0:
        raise ValueError("Cannot collate an empty audio or label sequence")
    layout = BatchLayout(lengths, packed)
    rows = [
        seq[..., :length].movedim(-1, 0)
        for seq, length in zip(sequences, lengths, strict=True)
    ]
    flat = torch.cat(rows, dim=0)
    return (flat if packed else layout.unpack(flat).movedim(1, -1)), layout


def collate_audio(
    sources: Sequence[Tensor],
    *,
    max_sample_len: int,
    hop_length: int,
    has_feature_extractor: bool,
    packed: bool = False,
) -> tuple[Tensor, BatchLayout]:
    max_length = (
        (max_sample_len + hop_length - 1) // hop_length
        if has_feature_extractor
        else max_sample_len
    )
    return collate_sequences(sources, max_length=max_length, packed=packed)
