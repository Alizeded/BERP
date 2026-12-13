"""Sequence geometry shared by padded and packed batches."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import accumulate

import torch
from torch import Tensor


class BatchLayout:
    """Describe time-major [B, T, ...] or packed [sum(T), ...] tensors.

    Lengths are host metadata, not device state. Derived tensors are created on
    the consumer's device, so the layout survives Lightning's batch transfer.
    """

    # Keep this an opaque metadata value rather than a frozen dataclass.
    # Lightning FSDP precision conversion recursively rewrites dataclasses.
    __slots__ = ("_seq_lens", "_packed", "_padded_width", "_offsets")

    def __init__(
        self,
        seq_lens: Sequence[int],
        packed: bool = False,
        padded_width: int | None = None,
    ) -> None:
        lengths = tuple(int(n) for n in seq_lens)
        if not lengths or min(lengths) < 0:
            raise ValueError("Expected nonempty, nonnegative sequence lengths")
        if padded_width is not None and padded_width < max(lengths):
            raise ValueError("Padded width cannot be smaller than the longest sequence")
        self._seq_lens = lengths
        self._packed = packed
        self._padded_width = padded_width
        self._offsets = (0, *accumulate(lengths))

    @property
    def seq_lens(self) -> tuple[int, ...]:
        return self._seq_lens

    @property
    def packed(self) -> bool:
        return self._packed

    @property
    def padded_width(self) -> int | None:
        return self._padded_width

    @property
    def batch_size(self) -> int:
        return len(self.seq_lens)

    @property
    def max_seq_len(self) -> int:
        return max(self.seq_lens) if self.padded_width is None else self.padded_width

    @property
    def num_elements(self) -> int:
        return self._offsets[-1]

    @property
    def offsets(self) -> tuple[int, ...]:
        return self._offsets

    def __repr__(self) -> str:
        return f"BatchLayout(seq_lens={self.seq_lens!r}, packed={self.packed!r}, padded_width={self.padded_width!r})"

    def to(self, device: torch.device | str, **kwargs: object) -> BatchLayout:
        """No device transfer is needed for integer metadata."""
        return self

    def as_packed(self) -> BatchLayout:
        return BatchLayout(self.seq_lens, True, self.padded_width)

    def as_padded(self) -> BatchLayout:
        return BatchLayout(self.seq_lens, False, self.padded_width)

    @classmethod
    def from_padding_mask(
        cls, mask: Tensor | None, batch_size: int, width: int
    ) -> BatchLayout:
        if mask is None:
            return cls((width,) * batch_size, padded_width=width)
        if mask.shape != (batch_size, width):
            raise ValueError("Padding mask does not match batch geometry")
        layout = cls(tuple((~mask.bool()).sum(dim=-1).tolist()), padded_width=width)
        if not torch.equal(mask.bool(), layout.padding_mask(mask.device)):
            raise ValueError("BatchLayout requires a right-padded mask")
        return layout

    def lengths(self, device: torch.device | str | None = None) -> Tensor:
        return torch.tensor(self.seq_lens, dtype=torch.long, device=device)

    def cu_seqlens(self, device: torch.device | str | None = None) -> Tensor:
        return torch.tensor(self.offsets, dtype=torch.int32, device=device)

    def sequence_ids(self, device: torch.device | str | None = None) -> Tensor:
        return torch.arange(self.batch_size, device=device).repeat_interleave(
            self.lengths(device), output_size=self.num_elements
        )

    def position_indices(self, device: torch.device | str | None = None) -> Tensor:
        starts = torch.tensor(self.offsets[:-1], device=device)
        return (
            torch.arange(self.num_elements, device=device)
            - starts[self.sequence_ids(device)]
        )

    def padding_mask(self, device: torch.device | str | None = None) -> Tensor:
        return (
            torch.arange(self.max_seq_len, device=device)[None, :]
            >= self.lengths(device)[:, None]
        )

    def optional_padding_mask(
        self, device: torch.device | str | None = None
    ) -> Tensor | None:
        if self.packed or self.num_elements == self.batch_size * self.max_seq_len:
            return None
        return self.padding_mask(device)

    def padded_indices(self, device: torch.device | str | None = None) -> Tensor:
        """Map each valid token to its flattened padded row position without nonzero."""
        ids = self.sequence_ids(device)
        starts = torch.tensor(self.offsets[:-1], device=device)
        return (
            ids * self.max_seq_len
            + torch.arange(self.num_elements, device=device)
            - starts[ids]
        )

    def pack(self, x: Tensor) -> Tensor:
        """Gather valid positions from padded rows."""
        rows = x.reshape(self.batch_size * self.max_seq_len, *x.shape[2:])
        if self.num_elements == self.batch_size * self.max_seq_len:
            return rows
        return rows.index_select(0, self.padded_indices(x.device))

    def unpack(self, x: Tensor, pad_value: float | int = 0) -> Tensor:
        """Scatter a packed tensor into padded rows filled with `pad_value`."""
        if x.shape[0] != self.num_elements:
            raise ValueError("Packed tensor length does not match BatchLayout")
        if self.num_elements == self.batch_size * self.max_seq_len:
            return x.reshape(self.batch_size, self.max_seq_len, *x.shape[1:])
        shape = (self.batch_size * self.max_seq_len, *x.shape[1:])
        flat = x.new_zeros(shape) if pad_value == 0 else x.new_full(shape, pad_value)
        flat.index_copy_(0, self.padded_indices(x.device), x)
        return flat.reshape(self.batch_size, self.max_seq_len, *x.shape[1:])

    def to_padded(self, x: Tensor, pad_value: float | int = 0) -> Tensor:
        return self.unpack(x, pad_value=pad_value) if self.packed else x

    def from_padded(self, x: Tensor) -> Tensor:
        return self.pack(x) if self.packed else x

    def zero_padding(self, x: Tensor) -> Tensor:
        """Zero invalid suffixes in a padded time-major tensor."""
        if self.num_elements == self.batch_size * self.max_seq_len:
            return x
        mask = self.padding_mask(x.device)
        mask = mask.reshape(*mask.shape, *((1,) * (x.ndim - 2)))
        return x.masked_fill(mask, 0)
