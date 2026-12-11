from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.criterions.hybrid_ssir_eval import HybridSSIREvalAdapter
from src.criterions.multi_task_regression import (
    MultiTaskRegressionCriterion,
    masked_temporal_mean,
    safe_pearson,
)
from src.data.batch_layout import BatchLayout
from src.network.models.room_parameter_estimator import (
    CANONICAL_E2E_TARGETS,
    HYBRID_TARGETS,
)
from src.training.loss_normalization import distributed_mean_scale, distributed_rmse
from src.utils.unitary_linear_norm import unitary_norm_inv


class TaskAdapter(nn.Module, ABC):
    """Strategy interface bridging backbone outputs to multi-task losses and predictions."""

    @abstractmethod
    def training_losses(
        self, net: nn.Module, batch: dict[str, Any], targets: Sequence[str]
    ) -> dict[str, torch.Tensor]:
        """Compute per-target training losses for ``targets``."""

    @abstractmethod
    def eval_metrics(
        self,
        net: nn.Module,
        batch: dict[str, Any],
        targets: Sequence[str],
        phase: Literal["val", "test"],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Compute per-target ``(l1_losses, corrcoefs)`` dictionaries for eval."""

    @abstractmethod
    def predict(
        self, net: nn.Module, batch: dict[str, Any], targets: Sequence[str]
    ) -> dict[str, torch.Tensor]:
        """Return utterance-level predictions keyed by canonical target names."""


def _extract_net_input(batch: Mapping[str, Any]) -> dict[str, Any]:
    if "net_input" in batch:
        return dict(batch["net_input"])
    return {"source": batch["raw"]}


def _extract_raw_tensor(batch: Mapping[str, Any]) -> torch.Tensor:
    if "net_input" in batch:
        inputs = batch["net_input"]
        source = inputs["source"]
        layout = inputs.get("layout")
        if isinstance(layout, BatchLayout) and layout.packed:
            # Baselines use channel-first padded tensors, even with packed collation.
            return layout.unpack(source).movedim(1, -1)
        return source
    return batch["raw"]


def _extract_groundtruth(batch: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
    gt = batch.get("groundtruth")
    if isinstance(gt, Mapping):
        return gt
    return batch


def _scale_utterance_losses(
    batch: Mapping[str, Any], losses: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    if not batch.get("dynamic_batch"):
        return losses
    count = next(iter(_extract_groundtruth(batch).values())).shape[0]
    scale = distributed_mean_scale(count, next(iter(losses.values())))
    return {target: loss * scale for target, loss in losses.items()}


class MaskedFrameAdapter(TaskAdapter):
    """Adapter for frame-level sequence models with optional padding masks."""

    def __init__(
        self,
        targets: Sequence[str] = CANONICAL_E2E_TARGETS,
        norm_span: Mapping[str, tuple[float, float]] | None = None,
    ) -> None:
        super().__init__()
        self.targets = tuple(targets)
        self.norm_span: dict[str, tuple[float, float]] = (
            dict(norm_span) if norm_span else {}
        )
        self.train_criterion = MultiTaskRegressionCriterion(
            targets=self.targets, phase="train", norm_span=self.norm_span
        )
        self.val_criterion = MultiTaskRegressionCriterion(
            targets=self.targets, phase="val", norm_span=self.norm_span
        )
        self.test_criterion = MultiTaskRegressionCriterion(
            targets=self.targets, phase="test", norm_span=self.norm_span
        )

    def _denormalize(self, target: str, value: torch.Tensor) -> torch.Tensor:
        if target in self.norm_span:
            lb, ub = self.norm_span[target]
            return unitary_norm_inv(value, lb=lb, ub=ub)
        return value

    def _criterion_for(
        self, phase: Literal["train", "val", "test"], targets: Sequence[str]
    ) -> MultiTaskRegressionCriterion:
        base = {
            "train": self.train_criterion,
            "val": self.val_criterion,
            "test": self.test_criterion,
        }[phase]
        if tuple(targets) == base.targets and self.norm_span == base.norm_span:
            return base
        return MultiTaskRegressionCriterion(
            targets=targets, phase=phase, norm_span=self.norm_span
        )

    def training_losses(
        self, net: nn.Module, batch: dict[str, Any], targets: Sequence[str]
    ) -> dict[str, torch.Tensor]:
        out = net(**_extract_net_input(batch))
        criterion = self._criterion_for("train", targets)
        result = criterion(
            out["predictions"],
            _extract_groundtruth(batch),
            out.get("padding_mask"),
            layout=out.get("layout"),
        )
        assert isinstance(result, dict)
        layout = out.get("layout")
        if batch.get("dynamic_batch") and isinstance(layout, BatchLayout):
            scale = distributed_mean_scale(
                layout.num_elements, next(iter(result.values()))
            )
            result = {target: loss * scale for target, loss in result.items()}
        return result

    def eval_metrics(
        self,
        net: nn.Module,
        batch: dict[str, Any],
        targets: Sequence[str],
        phase: Literal["val", "test"],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        out = net(**_extract_net_input(batch))
        criterion = self._criterion_for(phase, targets)
        result = criterion(
            out["predictions"],
            _extract_groundtruth(batch),
            out.get("padding_mask"),
            layout=out.get("layout"),
        )
        assert isinstance(result, tuple)
        return result

    def predict(
        self, net: nn.Module, batch: dict[str, Any], targets: Sequence[str]
    ) -> dict[str, torch.Tensor]:
        out = net(**_extract_net_input(batch))
        predictions = out["predictions"]
        padding_mask = out.get("padding_mask")

        results: dict[str, torch.Tensor] = {}
        for target in targets:
            pred = predictions[target]
            layout = out.get("layout")
            if pred.ndim == 3 or (
                isinstance(layout, BatchLayout) and layout.packed and pred.ndim == 2
            ):
                pred = pred[..., 0]
            collapsed = masked_temporal_mean(pred, padding_mask, layout=layout)
            results[target] = self._denormalize(target, collapsed)
        return results


class HybridSSIRAdapter(MaskedFrameAdapter):
    """Adapter for hybrid physics-guided (Th, Tt, volume, dist_src) estimation."""

    def __init__(
        self,
        targets: Sequence[str] = HYBRID_TARGETS,
        iter_times: int = 20,
        max_workers: int = 8,
        norm_span: Mapping[str, tuple[float, float]] | None = None,
    ) -> None:
        super().__init__(targets=targets, norm_span=norm_span)
        self.ssir_eval = HybridSSIREvalAdapter(
            iter_times=iter_times, max_workers=max_workers
        )

    def eval_metrics(
        self,
        net: nn.Module,
        batch: dict[str, Any],
        targets: Sequence[str],
        phase: Literal["val", "test"],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        if phase == "val":
            return super().eval_metrics(net, batch, self.targets, phase="val")

        out = net(**_extract_net_input(batch))
        predictions: dict[str, torch.Tensor] = dict(out["predictions"])
        for target in self.targets:
            if target in predictions:
                predictions[target] = self._denormalize(target, predictions[target])
        return self.ssir_eval(
            predictions,
            _extract_groundtruth(batch),
            out.get("padding_mask"),
            layout=out.get("layout"),
        )


class GaussianNLLAdapter(TaskAdapter):
    """Adapter for heteroscedastic baseline models returning ``(mean, var)``."""

    def __init__(self) -> None:
        super().__init__()
        self.nll_loss = nn.GaussianNLLLoss()
        self.l1_loss = nn.L1Loss()

    def _forward_mean_var(
        self, net: nn.Module, batch: dict[str, Any], targets: Sequence[str]
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        source = _extract_raw_tensor(batch)
        mean, var = net(source)
        num_targets = len(targets)
        if mean.ndim == 1:
            mean = (
                mean.unsqueeze(0)
                if source.shape[0] == 1 and num_targets > 1
                else mean.unsqueeze(-1)
            )
            var = (
                var.unsqueeze(0)
                if source.shape[0] == 1 and num_targets > 1
                else var.unsqueeze(-1)
            )

        means: dict[str, torch.Tensor] = {}
        vars_: dict[str, torch.Tensor] = {}
        for idx, target in enumerate(targets):
            means[target] = mean[..., idx].float()
            vars_[target] = var[..., idx].float().clamp(min=1e-6)
        return means, vars_

    def training_losses(
        self, net: nn.Module, batch: dict[str, Any], targets: Sequence[str]
    ) -> dict[str, torch.Tensor]:
        means, vars_ = self._forward_mean_var(net, batch, targets)
        gt_map = _extract_groundtruth(batch)
        losses = {
            target: self.nll_loss(means[target], gt_map[target].float(), vars_[target])
            for target in targets
        }
        return _scale_utterance_losses(batch, losses)

    def eval_metrics(
        self,
        net: nn.Module,
        batch: dict[str, Any],
        targets: Sequence[str],
        phase: Literal["val", "test"],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        del phase
        means, _ = self._forward_mean_var(net, batch, targets)
        gt_map = _extract_groundtruth(batch)
        l1_losses: dict[str, torch.Tensor] = {}
        corrcoefs: dict[str, torch.Tensor] = {}
        for target in targets:
            pred = means[target]
            gt = gt_map[target].float()
            l1_losses[target] = self.l1_loss(pred, gt)
            corrcoefs[target] = safe_pearson(pred, gt)
        return l1_losses, corrcoefs

    def predict(
        self, net: nn.Module, batch: dict[str, Any], targets: Sequence[str]
    ) -> dict[str, torch.Tensor]:
        means, _ = self._forward_mean_var(net, batch, targets)
        return means


class UtterancePointAdapter(TaskAdapter):
    """Adapter for utterance-level point-estimate baselines (CRNN, FullCNN, REnet, TAECNN)."""

    def __init__(self, loss_type: Literal["mse", "rmse", "l1"] = "mse") -> None:
        super().__init__()
        if loss_type not in ("mse", "rmse", "l1"):
            raise ValueError(
                f"Invalid loss_type {loss_type!r}; expected 'mse', 'rmse', or 'l1'."
            )
        self.loss_type = loss_type

    def _normalize_output(
        self, out: torch.Tensor, batch_size: int, num_targets: int
    ) -> torch.Tensor:
        if out.ndim == 0:
            return out.reshape(1, 1)
        if out.ndim == 1:
            if batch_size == 1 and out.shape[0] == num_targets:
                return out.unsqueeze(0)
            if num_targets == 1 and out.shape[0] == batch_size:
                return out.unsqueeze(-1)
            return out.mean().reshape(1, 1)
        if out.ndim == 2:
            if out.shape == (batch_size, num_targets):
                return out
            if num_targets == 1 and out.shape[0] == batch_size:
                return out.mean(dim=1, keepdim=True)
            if batch_size == 1 and out.shape[1] == num_targets:
                return out.mean(dim=0, keepdim=True)
            return out
        return out.mean(dim=1)

    def _forward_predictions(
        self, net: nn.Module, batch: dict[str, Any], targets: Sequence[str]
    ) -> dict[str, torch.Tensor]:
        source = _extract_raw_tensor(batch)
        raw_out = net(source)
        out = self._normalize_output(raw_out, source.shape[0], len(targets))
        return {target: out[:, idx].float() for idx, target in enumerate(targets)}

    def _compute_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "mse":
            return F.mse_loss(pred, target)
        if self.loss_type == "rmse":
            return torch.sqrt(F.mse_loss(pred, target) + 1e-8)
        return F.l1_loss(pred, target)

    def training_losses(
        self, net: nn.Module, batch: dict[str, Any], targets: Sequence[str]
    ) -> dict[str, torch.Tensor]:
        preds = self._forward_predictions(net, batch, targets)
        gt_map = _extract_groundtruth(batch)
        if batch.get("dynamic_batch") and self.loss_type == "rmse":
            return {
                target: distributed_rmse(preds[target], gt_map[target].float())
                for target in targets
            }
        losses = {
            target: self._compute_loss(preds[target], gt_map[target].float())
            for target in targets
        }
        return _scale_utterance_losses(batch, losses)

    def eval_metrics(
        self,
        net: nn.Module,
        batch: dict[str, Any],
        targets: Sequence[str],
        phase: Literal["val", "test"],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        del phase
        preds = self._forward_predictions(net, batch, targets)
        gt_map = _extract_groundtruth(batch)
        l1_losses: dict[str, torch.Tensor] = {}
        corrcoefs: dict[str, torch.Tensor] = {}
        for target in targets:
            pred = preds[target]
            gt = gt_map[target].float()
            l1_losses[target] = F.l1_loss(pred, gt)
            corrcoefs[target] = safe_pearson(pred, gt)
        return l1_losses, corrcoefs

    def predict(
        self, net: nn.Module, batch: dict[str, Any], targets: Sequence[str]
    ) -> dict[str, torch.Tensor]:
        return self._forward_predictions(net, batch, targets)
