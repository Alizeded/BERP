from collections.abc import Mapping, Sequence
from typing import Any, cast

import torch
import torch.nn as nn
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric, MinMetric

from src.network.checkpoint_compat import remap_legacy_checkpoint_state_dict
from src.network.models.room_parameter_estimator import CANONICAL_E2E_TARGETS
from src.network.optim import build_optimizer_config
from src.network.task_adapters import (
    HybridSSIRAdapter,
    MaskedFrameAdapter,
    TaskAdapter,
)


class MultiTaskRegressorModule(LightningModule):
    """Unified LightningModule for multi-task room parameter estimation."""

    def __init__(
        self,
        net: nn.Module,
        optimizer: Any,
        targets: Sequence[str] = CANONICAL_E2E_TARGETS,
        eval_targets: Sequence[str] | None = None,
        scheduler: Any = None,
        optim_cfg: Mapping[str, Any] | None = None,
        target_weights: Mapping[str, float] | None = None,
        adapter: TaskAdapter | None = None,
        norm_span: Mapping[str, tuple[float, float]] | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(
            logger=False, ignore=["net", "adapter", "optimizer", "scheduler"]
        )

        self.net = net
        self.optimizer_factory = optimizer
        self.scheduler_factory = scheduler
        self.targets = tuple(targets)
        self.norm_span: dict[str, tuple[float, float]] = (
            dict(norm_span) if norm_span else {}
        )

        if adapter is None:
            self.adapter: TaskAdapter = MaskedFrameAdapter(
                targets=self.targets, norm_span=self.norm_span
            )
        else:
            self.adapter = adapter
            if (
                self.norm_span
                and isinstance(self.adapter, MaskedFrameAdapter)
                and not self.adapter.norm_span
            ):
                self.adapter.norm_span = dict(self.norm_span)
                self.adapter.train_criterion.norm_span = dict(self.norm_span)
                self.adapter.val_criterion.norm_span = dict(self.norm_span)
                self.adapter.test_criterion.norm_span = dict(self.norm_span)

        if eval_targets is not None:
            self.eval_targets = tuple(eval_targets)
        elif isinstance(self.adapter, HybridSSIRAdapter):
            self.eval_targets = CANONICAL_E2E_TARGETS
        else:
            self.eval_targets = self.targets

        weights: dict[str, float] = dict.fromkeys(self.targets, 1.0)
        if optim_cfg:
            for target in self.targets:
                weight_key = f"{target}_weight"
                if weight_key in optim_cfg:
                    weights[target] = float(optim_cfg[weight_key])
        if target_weights:
            for target, weight in target_weights.items():
                weights[target] = float(weight)
        self.target_weights = weights

        self.train_total_loss = MeanMetric()
        self.val_total_loss = MeanMetric()
        self.test_total_loss = MeanMetric()

        self.train_losses = nn.ModuleDict(
            {target: MeanMetric() for target in self.targets}
        )
        self.val_l1 = nn.ModuleDict({target: MeanMetric() for target in self.targets})
        self.val_corrcoef = nn.ModuleDict(
            {target: MeanMetric() for target in self.targets}
        )
        self.val_l1_best = nn.ModuleDict(
            {target: MinMetric() for target in self.targets}
        )
        self.val_corrcoef_best = nn.ModuleDict(
            {target: MaxMetric() for target in self.targets}
        )
        self.test_l1 = nn.ModuleDict(
            {target: MeanMetric() for target in self.eval_targets}
        )
        self.test_corrcoef = nn.ModuleDict(
            {target: MeanMetric() for target in self.eval_targets}
        )

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.net(*args, **kwargs)

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        state_dict = checkpoint.get("state_dict")
        if isinstance(state_dict, dict):
            checkpoint["state_dict"] = remap_legacy_checkpoint_state_dict(
                state_dict, targets=self.targets
            )

    def on_train_start(self) -> None:
        self.val_total_loss.reset()
        for target in self.targets:
            cast(MeanMetric, self.val_l1[target]).reset()
            cast(MinMetric, self.val_l1_best[target]).reset()
            cast(MeanMetric, self.val_corrcoef[target]).reset()
            cast(MaxMetric, self.val_corrcoef_best[target]).reset()

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        del batch_idx
        losses = self.adapter.training_losses(self.net, batch, self.targets)
        first_loss = next(iter(losses.values()))
        total_loss = torch.zeros((), device=first_loss.device, dtype=first_loss.dtype)

        for target, loss in losses.items():
            total_loss = total_loss + self.target_weights.get(target, 1.0) * loss
            metric = cast(MeanMetric, self.train_losses[target])
            metric(loss)
            self.log(
                f"train/loss/{target}",
                metric,
                on_step=True,
                on_epoch=True,
                prog_bar=False,
                sync_dist=True,
            )

        self.train_total_loss(total_loss)
        self.log(
            "train/loss/total",
            self.train_total_loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        return total_loss

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        del batch_idx
        l1_losses, corrcoefs = self.adapter.eval_metrics(
            self.net, batch, self.targets, phase="val"
        )
        first_loss = next(iter(l1_losses.values()))
        total_loss = torch.zeros((), device=first_loss.device, dtype=first_loss.dtype)

        for target, loss in l1_losses.items():
            total_loss = total_loss + self.target_weights.get(target, 1.0) * loss
            if target in self.val_l1:
                metric = cast(MeanMetric, self.val_l1[target])
                metric(loss)
                self.log(
                    f"val/l1/{target}",
                    metric,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    sync_dist=True,
                )

        for target, corr in corrcoefs.items():
            if target in self.val_corrcoef:
                metric = cast(MeanMetric, self.val_corrcoef[target])
                metric(corr)
                self.log(
                    f"val/corrcoef/{target}",
                    metric,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    sync_dist=True,
                )

        self.val_total_loss(total_loss)
        self.log(
            "val/loss/total",
            self.val_total_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

    def on_validation_epoch_end(self) -> None:
        for target in self.targets:
            l1_cur = cast(MeanMetric, self.val_l1[target]).compute()
            l1_best = cast(MinMetric, self.val_l1_best[target])
            l1_best(l1_cur)
            self.log(
                f"val/l1_best/{target}",
                l1_best.compute(),
                sync_dist=True,
                prog_bar=False,
            )

            corr_cur = cast(MeanMetric, self.val_corrcoef[target]).compute()
            corr_best = cast(MaxMetric, self.val_corrcoef_best[target])
            corr_best(corr_cur)
            self.log(
                f"val/corrcoef_best/{target}",
                corr_best.compute(),
                sync_dist=True,
                prog_bar=False,
            )

    def test_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        del batch_idx
        l1_losses, corrcoefs = self.adapter.eval_metrics(
            self.net, batch, self.eval_targets, phase="test"
        )
        first_loss = next(iter(l1_losses.values()))
        total_loss = torch.zeros((), device=first_loss.device, dtype=first_loss.dtype)

        for target, loss in l1_losses.items():
            total_loss = total_loss + self.target_weights.get(target, 1.0) * loss
            if target in self.test_l1:
                metric = cast(MeanMetric, self.test_l1[target])
                metric(loss)
                self.log(
                    f"test/l1/{target}",
                    metric,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    sync_dist=True,
                )

        for target, corr in corrcoefs.items():
            if target in self.test_corrcoef:
                metric = cast(MeanMetric, self.test_corrcoef[target])
                metric(corr)
                self.log(
                    f"test/corrcoef/{target}",
                    metric,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    sync_dist=True,
                )

        self.test_total_loss(total_loss)
        self.log(
            "test/loss/total",
            self.test_total_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

    def predict_step(
        self, batch: dict[str, Any], batch_idx: int, dataloader_idx: int = 0
    ) -> dict[str, torch.Tensor]:
        del batch_idx, dataloader_idx
        return self.adapter.predict(self.net, batch, self.targets)

    def configure_optimizers(self) -> Any:
        return build_optimizer_config(
            self.net.parameters(),
            optimizer_factory=self.optimizer_factory,
            scheduler_factory=self.scheduler_factory,
            optim_cfg=self.hparams.get("optim_cfg"),
            monitor="val/loss/total",
            interval="epoch",
        )
