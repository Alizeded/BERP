"""Lightning adapters for global batch plans and distributed evaluation."""

from collections.abc import Sequence
from typing import Any

from lightning import Trainer
from lightning.pytorch.overrides.distributed import UnrepeatedDistributedSampler
from torch.utils.data import Dataset, DistributedSampler, Sampler

from src.training.samplers import (
    BatchingConfig,
    DynamicBatchSampler,
    LengthBucketSampler,
)


def trainer_batching_kwargs(config: BatchingConfig | None) -> dict[str, bool | int]:
    """Configure Lightning before Trainer construction for dynamic batch plans."""
    if config is None or not config.dynamic:
        return {}
    return {
        "use_distributed_sampler": False,
        "reload_dataloaders_every_n_epochs": 1,
    }


def train_batch_sampler(
    sizes: Sequence[int],
    config: BatchingConfig,
    *,
    batch_size: int,
    packed: bool,
    shuffle: bool,
    trainer: Trainer | None,
    weights: Sequence[float] | None = None,
    replacement: bool = False,
) -> DynamicBatchSampler:
    world_size = trainer.world_size if trainer is not None else 1
    rank = trainer.global_rank if trainer is not None else 0
    epoch = trainer.current_epoch if trainer is not None else 0
    if (
        trainer is not None
        and world_size > 1
        and trainer._accelerator_connector.use_distributed_sampler
    ):
        raise ValueError(
            "Dynamic batching requires Trainer(use_distributed_sampler=False)"
        )
    if (
        trainer is not None
        and trainer.max_epochs != 1
        and not getattr(trainer, "fast_dev_run", False)
        and getattr(trainer, "reload_dataloaders_every_n_epochs", 0) != 1
    ):
        raise ValueError(
            "Dynamic batching requires Trainer(reload_dataloaders_every_n_epochs=1)"
        )
    sampler = LengthBucketSampler(
        sizes,
        bucket_size=config.bucket_size,
        seed=config.seed if config.seed is not None else 0,
        shuffle=shuffle,
        weights=weights,
        replacement=replacement,
    )
    sampler.set_epoch(epoch)
    method = config.token_count_method
    if method == "auto":
        method = "real_length" if packed else "max_length"
    if method == "real_length" and not packed:
        raise ValueError("real_length token counting requires packed collation")
    batch_sampler = DynamicBatchSampler(
        sampler,
        max_tokens=config.max_tokens,
        max_sentences=config.max_sentences
        if config.max_sentences is not None
        else batch_size,
        token_count_method=method,
        required_batch_size_multiple=config.required_batch_size_multiple,
        rank=rank,
        world_size=world_size,
        drop_last=config.drop_last,
        shuffle_batches=config.shuffle_batches,
    )
    if sizes and not len(batch_sampler):
        raise ValueError("No training batches remain after distributed partitioning")
    return batch_sampler


def evaluation_sampler(
    dataset: Dataset[Any],
    config: BatchingConfig,
    trainer: Trainer | None,
    *,
    predict: bool = False,
) -> Sampler[int] | None:
    """When dynamic batching owns training sharding, also shard eval loaders."""
    if not config.dynamic or trainer is None or trainer.world_size == 1:
        return None
    if trainer._accelerator_connector.use_distributed_sampler:
        # Standalone evaluation with a normal Trainer can use its default.
        return None
    cls = UnrepeatedDistributedSampler if predict else DistributedSampler
    return cls(
        dataset,
        num_replicas=trainer.world_size,
        rank=trainer.global_rank,
        shuffle=False,
    )
