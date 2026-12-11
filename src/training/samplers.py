"""Deterministic, length-aware batch planning for Lightning DataLoaders."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch.utils.data import Sampler

TokenCountMethod = Literal["max_length", "real_length"]


def batch_with_constraints(
    indices: Sequence[int],
    sizes: Sequence[int],
    *,
    max_tokens: int | None = None,
    max_sentences: int | None = None,
    token_count_method: TokenCountMethod = "max_length",
    required_batch_size_multiple: int = 1,
) -> list[list[int]]:
    """Form consecutive batches without exceeding either budget.

    After alignment, reconsider the unconsumed suffix instead of losing its
    length statistics (which can otherwise cause token-budget overflow).
    """
    if max_tokens is None and max_sentences is None:
        raise ValueError("At least one batch constraint is required")
    if (
        max_tokens is not None
        and max_tokens <= 0
        or max_sentences is not None
        and max_sentences <= 0
    ):
        raise ValueError("Batch constraints must be positive")
    if (
        token_count_method not in ("max_length", "real_length")
        or required_batch_size_multiple < 1
    ):
        raise ValueError("Invalid batching configuration")

    batches: list[list[int]] = []
    start = 0
    while start < len(indices):
        end, longest, total = start, 0, 0
        while end < len(indices):
            idx = indices[end]
            if not 0 <= idx < len(sizes) or sizes[idx] <= 0:
                raise ValueError(f"Invalid sample index or length: {idx}")
            length = sizes[idx]
            longest = max(longest, length)
            total += length
            count = end - start + 1
            tokens = longest * count if token_count_method == "max_length" else total
            if (max_tokens is not None and tokens > max_tokens) or (
                max_sentences is not None and count > max_sentences
            ):
                break
            end += 1
        count = end - start
        if count == 0:
            raise ValueError(f"Sample {indices[start]} exceeds the token budget")
        if count >= required_batch_size_multiple:
            count -= count % required_batch_size_multiple
        stop = start + count
        batches.append(list(indices[start:stop]))
        start = stop
    return batches


class LengthBucketSampler(Sampler[int]):
    """Shuffle a cached length ordering in local buckets using seed + epoch."""

    def __init__(
        self,
        sizes: Sequence[int],
        *,
        bucket_size: int = 512,
        seed: int = 0,
        shuffle: bool = True,
        weights: Sequence[float] | None = None,
        replacement: bool = False,
    ) -> None:
        if bucket_size < 0 or any(n <= 0 for n in sizes):
            raise ValueError("Bucket size must be nonnegative and lengths positive")
        if weights is not None and len(weights) != len(sizes):
            raise ValueError("Weights must align with dataset lengths")
        self.sizes = tuple(int(n) for n in sizes)
        self.bucket_size = bucket_size
        self.seed = seed
        self.shuffle = shuffle
        self.weights = (
            None if weights is None else torch.tensor(weights, dtype=torch.double)
        )
        self.replacement = replacement
        self.epoch = 0
        self._sorted = sorted(
            range(len(sizes)), key=self.sizes.__getitem__, reverse=True
        )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.sizes)

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        if self.weights is not None and len(self):
            # Preserve weighted draw order at the window level, then sort lengths
            # locally. A global re-sort would erase priority without replacement.
            drawn = torch.multinomial(
                self.weights, len(self), self.replacement, generator=generator
            ).tolist()
            if not self.bucket_size:
                return iter(drawn)
            return iter(
                [
                    idx
                    for start in range(0, len(drawn), self.bucket_size)
                    for idx in sorted(
                        drawn[start : start + self.bucket_size],
                        key=self.sizes.__getitem__,
                        reverse=True,
                    )
                ]
            )
        elif not self.bucket_size:
            return iter(
                torch.randperm(len(self), generator=generator).tolist()
                if self.shuffle
                else range(len(self))
            )
        else:
            order = self._sorted
        if not self.shuffle and self.weights is None:
            return iter(order)
        buckets = [
            order[i : i + self.bucket_size]
            for i in range(0, len(order), self.bucket_size)
        ]
        shuffled: list[int] = []
        for bucket_idx in torch.randperm(len(buckets), generator=generator).tolist():
            bucket = buckets[bucket_idx]
            shuffled.extend(
                bucket[i]
                for i in torch.randperm(len(bucket), generator=generator).tolist()
            )
        return iter(shuffled)


class DynamicBatchSampler(Sampler[list[int]]):
    """Materialize one global plan and shard complete batches across ranks."""

    def __init__(
        self,
        sampler: LengthBucketSampler,
        *,
        max_tokens: int | None = None,
        max_sentences: int | None = None,
        token_count_method: TokenCountMethod = "max_length",
        required_batch_size_multiple: int = 1,
        rank: int = 0,
        world_size: int = 1,
        drop_last: bool = False,
        shuffle_batches: bool = False,
    ) -> None:
        if not 0 <= rank < world_size:
            raise ValueError("Invalid distributed rank/world size")
        self.sampler = sampler  # Lightning invokes set_epoch on batch_sampler.sampler
        self.max_tokens = max_tokens
        self.max_sentences = max_sentences
        self.token_count_method: TokenCountMethod = token_count_method
        self.required_batch_size_multiple = required_batch_size_multiple
        self.rank = rank
        self.world_size = world_size
        self.drop_last = drop_last
        self.shuffle_batches = shuffle_batches
        self._epoch: int | None = None
        self._batches: list[list[int]] = []

    def set_epoch(self, epoch: int) -> None:
        self.sampler.set_epoch(epoch)

    def _build_plan(self) -> list[list[int]]:
        if self._epoch == self.sampler.epoch:
            return self._batches
        batches = batch_with_constraints(
            list(self.sampler),
            self.sampler.sizes,
            max_tokens=self.max_tokens,
            max_sentences=self.max_sentences,
            token_count_method=self.token_count_method,
            required_batch_size_multiple=self.required_batch_size_multiple,
        )
        if self.shuffle_batches and batches:
            g = torch.Generator().manual_seed(
                self.sampler.seed + self.sampler.epoch + 1
            )
            batches = [
                batches[i] for i in torch.randperm(len(batches), generator=g).tolist()
            ]
        remainder = len(batches) % self.world_size
        if remainder:
            if self.drop_last:
                del batches[-remainder:]
            else:
                tail = batches[-remainder:]
                # Split within the incomplete rank group so budgets and lengths
                # remain valid. Duplicate only if too few samples to split.
                while len(tail) < self.world_size:
                    idx = max(range(len(tail)), key=lambda i: len(tail[i]))
                    batch = tail[idx]
                    if len(batch) == 1:
                        tail.append(tail[(len(tail) - remainder) % remainder].copy())
                    else:
                        multiple = self.required_batch_size_multiple
                        cut = multiple if len(batch) > multiple else len(batch) // 2
                        if multiple == 1:
                            cut = len(batch) // 2
                        tail[idx : idx + 1] = [batch[:cut], batch[cut:]]
                batches[-remainder:] = tail
        self._epoch = self.sampler.epoch
        self._batches = batches[self.rank :: self.world_size]
        return self._batches

    def __len__(self) -> int:
        return len(self._build_plan())

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._build_plan())


@dataclass
class BatchingConfig:
    mode: Literal["fixed", "dynamic"] = "fixed"
    max_tokens: int | None = None
    max_sentences: int | None = None
    token_count_method: Literal["auto", "max_length", "real_length"] = "auto"
    bucket_size: int = 512
    seed: int | None = 0
    required_batch_size_multiple: int = 1
    shuffle_batches: bool = False
    drop_last: bool = False

    def __post_init__(self) -> None:
        if self.seed is None:
            self.seed = 0
        if self.mode not in ("fixed", "dynamic"):
            raise ValueError(f"Unknown batching mode: {self.mode}")
        if self.token_count_method not in ("auto", "max_length", "real_length"):
            raise ValueError("Unknown token count method")
        if self.bucket_size < 0 or self.required_batch_size_multiple < 1:
            raise ValueError("Invalid bucket size or required batch multiple")
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.max_sentences is not None and self.max_sentences <= 0:
            raise ValueError("max_sentences must be positive")

    @property
    def dynamic(self) -> bool:
        return self.mode == "dynamic"
