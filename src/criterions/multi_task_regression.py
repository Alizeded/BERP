from collections.abc import Mapping, Sequence
from typing import Any, Literal

import torch
import torch.nn as nn
from torchmetrics import PearsonCorrCoef

from src.utils.unitary_linear_norm import unitary_norm_inv


def masked_temporal_mean(
    pred: torch.Tensor, padding_mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Average frame-level predictions over valid (non-padded) time steps."""
    if pred.ndim == 1:
        return pred

    if padding_mask is not None and padding_mask.any():
        valid = (~padding_mask.bool()).to(dtype=pred.dtype)
        if pred.ndim == 3:
            valid = valid.unsqueeze(-1)
        denom = valid.sum(dim=1).clamp(min=1.0)
        return (pred * valid).sum(dim=1) / denom

    return pred.mean(dim=1)


def safe_pearson(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute batch-wise absolute Pearson correlation per the published paper protocol."""
    pred_f = pred.detach().reshape(-1).float()
    target_f = target.detach().reshape(-1).float()
    if pred_f.numel() < 2 or target_f.numel() < 2:
        return pred_f.new_tensor(0.0)
    if pred_f.std(unbiased=False) == 0 or target_f.std(unbiased=False) == 0:
        return pred_f.new_tensor(0.0)

    metric = PearsonCorrCoef().to(pred_f.device)
    corr = metric(pred_f, target_f).abs()
    return torch.nan_to_num(corr, nan=0.0)


def _unpack_predictions(
    predictions: Mapping[str, Any], padding_mask: torch.Tensor | None
) -> tuple[Mapping[str, torch.Tensor], torch.Tensor | None]:
    if "predictions" in predictions and isinstance(predictions["predictions"], Mapping):
        if padding_mask is None:
            padding_mask = predictions.get("padding_mask")
        return predictions["predictions"], padding_mask
    return predictions, padding_mask


class MultiTaskRegressionCriterion(nn.Module):
    """Multi-target masked SmoothL1 (train) or L1 + absolute Pearson (val/test) criterion."""

    def __init__(
        self,
        targets: Sequence[str],
        phase: Literal["train", "val", "test"] = "train",
        norm_span: Mapping[str, tuple[float, float]] | None = None,
    ) -> None:
        super().__init__()
        if phase not in ("train", "val", "test"):
            raise ValueError(
                f"Invalid phase {phase!r}; expected 'train', 'val', or 'test'."
            )
        self.targets = tuple(targets)
        self.phase = phase
        self.norm_span: dict[str, tuple[float, float]] = (
            dict(norm_span) if norm_span else {}
        )
        self.smooth_l1 = nn.SmoothL1Loss()
        self.l1 = nn.L1Loss()

    def forward(
        self,
        predictions: Mapping[str, Any],
        groundtruth: Mapping[str, torch.Tensor],
        padding_mask: torch.Tensor | None = None,
    ) -> (
        dict[str, torch.Tensor]
        | tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]
    ):
        pred_map, resolved_mask = _unpack_predictions(predictions, padding_mask)

        if self.phase == "train":
            losses: dict[str, torch.Tensor] = {}
            for target in self.targets:
                pred = pred_map[target].float()
                gt = groundtruth[target].float()
                if pred.ndim == 2:
                    gt_seq = gt.unsqueeze(1).expand_as(pred) if gt.ndim == 1 else gt
                    if resolved_mask is not None and resolved_mask.any():
                        valid = ~resolved_mask.bool()
                        losses[target] = self.smooth_l1(
                            pred.masked_select(valid), gt_seq.masked_select(valid)
                        )
                    else:
                        losses[target] = self.smooth_l1(pred, gt_seq)
                else:
                    losses[target] = self.smooth_l1(pred, gt)
            return losses

        l1_losses: dict[str, torch.Tensor] = {}
        corrcoefs: dict[str, torch.Tensor] = {}
        for target in self.targets:
            pred_u = masked_temporal_mean(pred_map[target].float(), resolved_mask)
            if target in self.norm_span:
                lb, ub = self.norm_span[target]
                pred_u = unitary_norm_inv(pred_u, lb=lb, ub=ub)
            gt = groundtruth[target].float()
            l1_losses[target] = self.l1(pred_u, gt)
            corrcoefs[target] = safe_pearson(pred_u, gt)
        return l1_losses, corrcoefs
