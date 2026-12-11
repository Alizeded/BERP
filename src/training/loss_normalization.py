"""Normalize a dynamic rank-local mean to the global sample/frame mean."""

import torch
import torch.distributed as dist


def distributed_mean_scale(count: int, reference: torch.Tensor) -> torch.Tensor:
    """DDP averages gradients across ranks, so weight means by valid counts."""
    local = reference.new_tensor(count, dtype=torch.float32)
    if not dist.is_available() or not dist.is_initialized():
        return local.new_ones(())
    total = local.clone()
    dist.all_reduce(total, op=dist.ReduceOp.SUM)
    return local * dist.get_world_size() / total.clamp_min(1)


def distributed_rmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Global RMSE with the correct gradient under DDP's gradient averaging."""
    squared_error = (pred - target).square()
    if not dist.is_available() or not dist.is_initialized():
        return torch.sqrt(squared_error.mean() + 1e-8)
    local_sum = squared_error.sum()
    statistics = torch.stack(
        (local_sum.detach(), local_sum.new_tensor(squared_error.numel()))
    )
    dist.all_reduce(statistics, op=dist.ReduceOp.SUM)
    total_sum, total_count = statistics
    global_rmse = torch.sqrt(total_sum / total_count.clamp_min(1) + 1e-8)
    local_gradient_term = (
        local_sum * dist.get_world_size() / (2 * total_count.clamp_min(1) * global_rmse)
    )
    # Preserve the global value while retaining only the rank-local gradient contribution.
    return global_rmse + (local_gradient_term - local_gradient_term.detach())
