from collections.abc import Mapping
from typing import Any

import torch
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric, MinMetric

from src.criterions.label_smoothed_cross_entropy import (
    LabelSmoothedCrossEntropyCriterion,
    smooth,
)
from src.data.batch_layout import BatchLayout
from src.network.optim import build_optimizer_config
from src.training.loss_normalization import distributed_mean_scale

# ========================= numEstimator Module =========================


class numEstimatorModule(LightningModule):
    """a `LightningModule`

    A `LightningModule` implements 8 key methods:

    ```python
    def __init__(self):
    # Define initialization code here.

    def setup(self, stage):
    # Things to setup before each stage, 'fit', 'validate', 'test', 'predict'.
    # This hook is called on every process when using DDP.

    def training_step(self, batch, batch_idx):
    # The complete training step.

    def validation_step(self, batch, batch_idx):
    # The complete validation step.

    def test_step(self, batch, batch_idx):
    # The complete test step.

    def predict_step(self, batch, batch_idx):
    # The complete predict step.

    def configure_optimizers(self):
    # Define and configure optimizers and LR schedulers.
    ```

    Docs:
        https://lightning.ai/docs/pytorch/latest/common/lightning_module.html
    """

    def __init__(
        self,
        net: torch.nn.Module,
        optimizer: Any,
        optim_cfg: Mapping[str, Any] | None = None,
        scheduler: Any = None,
    ):
        """Initialize a denoiserClassiferModule.

        :param net: The model to train.
        :param optimizer: The optimizer to use for training.
        :param scheduler: The learning rate scheduler to use for training.
        """
        super().__init__()

        # this line allows to metricess init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(
            logger=False, ignore=["net", "optimizer", "scheduler"]
        )

        self.numEstimator: Any = net
        self.optimizer_factory = optimizer
        self.scheduler_factory = scheduler

        # loss function
        self.criterion = LabelSmoothedCrossEntropyCriterion(label_smoothing=0.1)

        # metric objects for calculating and averaging metricuracy across batches

        self.train_l1 = MeanMetric()
        self.val_l1 = MeanMetric()
        self.test_l1 = MeanMetric()

        self.train_f1 = MeanMetric()
        self.val_f1 = MeanMetric()
        self.test_f1 = MeanMetric()

        self.val_accu = MeanMetric()
        self.test_accu = MeanMetric()

        # for averaging loss across batches
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

        # for tracking best so far validation metricuracy
        self.val_l1_best = MinMetric()
        self.val_f1_best = MaxMetric()
        self.val_accu_best = MaxMetric()

        # activate manual optimization
        self.automatic_optimization = True

    def forward(
        self,
        source: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        layout: BatchLayout | None = None,
    ) -> dict[str, Any]:
        """Perform a forward pass through the model self.numEstimator.
        and self.numEstimator.

        :param x: A tensor of mixed audio.
        :return: A tensor of predicted logits.
        """
        net_output = self.numEstimator(source, padding_mask, layout=layout)

        return net_output

    @staticmethod
    def _padded_targets(
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        targets = batch["groundtruth"]
        layout = targets.get("target_layout")
        if isinstance(layout, BatchLayout):
            return layout.to_padded(targets["target"]), layout.as_padded().padding_mask(
                targets["target"].device
            )
        return targets["target"], targets["target_padding_mask"]

    def model_step(
        self,
        batch: dict[str, Any],
        smooth: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Perform a single model step on a batch of data.

        :param batch: A batch of data (a Dict) containing
        the input tensor of mixed audio and target mixed speech label and padding mask.

        :return: A tuple containing the model predictions, loss, l1 distance, metricuracy and f1 score.

        """

        # # unmask the padded labels
        # mixed_label = mixed_label.masked_select(~padding_mask)

        net_output = self.forward(**batch["net_input"])
        log_prob = self.numEstimator.get_normalized_probs(net_output, log_prob=True)
        optim_cfg = self.hparams.get("optim_cfg") or {}
        smooth_window = int(optim_cfg.get("smooth_window") or 64)
        targets, target_mask = self._padded_targets(batch)
        loss, l1, accu, f1 = self.criterion(
            log_prob,
            targets,
            net_output["padding_mask"],
            target_mask,
            reduce=True,
            smooth=smooth,
            smooth_window=smooth_window,
        )

        if batch.get("dynamic_batch") and self.training:
            layout = net_output.get("layout")
            target_layout = batch["groundtruth"].get("target_layout")
            if isinstance(layout, BatchLayout) and isinstance(
                target_layout, BatchLayout
            ):
                count = sum(
                    min(a, b)
                    for a, b in zip(
                        layout.seq_lens, target_layout.seq_lens, strict=True
                    )
                )
                loss = loss * distributed_mean_scale(count, loss)
        return log_prob, loss, l1, accu, f1

    def on_train_start(self) -> None:
        """Lightning hook that is called when training begins."""
        # by default lightning executes validation step sanity checks before training starts,
        # so it's worth to make sure validation metrics don't store results from these checks

        self.val_loss.reset()

        self.val_l1.reset()
        self.val_l1_best.reset()

        self.val_f1.reset()
        self.val_f1_best.reset()

        self.val_accu.reset()
        self.val_accu_best.reset()

    def training_step(
        self,
        batch: dict[str, Any],
        batch_idx: int,
    ) -> torch.Tensor:
        """Perform a single training step on a batch of data from the training set.

        :param batch: A batch of data (a Dict) containing
         the input tensor of mixed audio and target mixed speech label and padding mask.
        :param batch_idx: The index of the current batch.
        :return: A tensor of losses between model predictions and targets
         for numEstimator.
        """

        # forward pass and calculate loss
        _, loss, l1, accu, f1 = self.model_step(batch)

        # update and log metrics
        self.train_loss(loss)
        self.train_l1(l1)
        self.train_f1(f1)

        self.log(
            "train/loss",
            self.train_loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        self.log(
            "train/l1_dist",
            self.train_l1,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        self.log(
            "train/F1_score",
            self.train_f1,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

        # return loss or backpropagation will fail
        return loss

    def on_train_epoch_end(self) -> None:
        """Lightning hook that is called when a training epoch ends."""
        pass

    def validation_step(
        self,
        batch: dict[str, Any],
        batch_idx: int,
    ) -> None:
        """Perform a single validation step on a batch of data from the validation set.

        :param batch: A batch of data (a Dict) containing
         the input tensor of mixed audio and target mixed speech label and padding mask.
        :param batch_idx: The index of the current batch.
        """
        (
            _,
            loss,
            l1,
            accu,
            f1,
        ) = self.model_step(batch)

        # update and log metrics
        self.val_loss(loss)

        self.val_l1(l1)

        self.val_f1(f1)

        self.val_accu(accu)

        self.log(
            "val/loss",
            self.val_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

        self.log(
            "val/l1_dist",
            self.val_l1,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

        self.log(
            "val/F1_score",
            self.val_f1,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

        self.log(
            "val/accuracy",
            self.val_accu,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

    def on_validation_epoch_end(self) -> None:
        "Lightning hook that is called when a validation epoch ends."

        l1s = self.val_l1.compute()  # get current val metric
        self.val_l1_best(l1s)  # update best val metric

        f1s = self.val_f1.compute()  # get current val metric
        self.val_f1_best(f1s)  # update best val metric

        accus = self.val_accu.compute()  # get current val metric
        self.val_accu_best(accus)  # update best val metric

        # log `val_metric_best` as a value through `.compute()` method, instead of as a metric object
        # otherwise metric would be reset by lightning after each epoch
        self.log(
            "val/loss_l1_best",
            self.val_l1_best.compute(),
            sync_dist=True,
            prog_bar=True,
        )

        self.log(
            "val/F1_score_best",
            self.val_f1_best.compute(),
            sync_dist=True,
            prog_bar=True,
        )

        self.log(
            "val/accuracy_best",
            self.val_accu_best.compute(),
            sync_dist=True,
            prog_bar=True,
        )

    def test_step(
        self,
        batch: dict[str, Any],
        batch_idx: int,
    ) -> None:
        """Perform a single test step on a batch of data from the test set.

        :param batch: A batch of data (a Dict) containing
         the input tensor of mixed audio and target mixed speech label and padding mask.
        :param batch_idx: The index of the current batch.
        """

        # forward pass and calculate loss
        _, loss, l1, accu, f1 = self.model_step(batch, smooth=True)

        # update and log metrics
        self.test_loss(loss)

        self.test_l1(l1)

        self.test_f1(f1)

        self.test_accu(accu)

        self.log(
            "test/loss",
            self.test_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

        self.log(
            "test/l1_dist",
            self.test_l1,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

        self.log(
            "test/F1_score",
            self.test_f1,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

        self.log(
            "test/accuracy",
            self.test_accu,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

    def on_test_epoch_end(self) -> None:
        """Lightning hook that is called when a test epoch ends."""
        pass

    def predict_step(
        self,
        batch: dict[str, Any],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> dict[str, Any]:
        """Perform a single prediction step on a batch of data from the test set.

        :param batch: A batch of data (a Dict) containing
         the input tensor of mixed audio and target mixed speech label and padding mask.

        :param batch_idx: The index of the current batch.

        :return: A Dict containing the model predictions.
        """
        del batch_idx, dataloader_idx
        groundtruth, padding_mask = self._padded_targets(batch)
        log_prob, _, _, _, _ = self.model_step(batch)

        pred_label = torch.argmax(log_prob, dim=-1)  # B T C -> B T

        # smooth the predictions
        optim_cfg = self.hparams.get("optim_cfg") or {}
        smooth_window = int(optim_cfg.get("smooth_window") or 64)
        pred_smoothed = [
            smooth(row.tolist(), window=smooth_window)
            if row.numel() >= smooth_window
            else row.tolist()
            for row in pred_label
        ]
        gt_smoothed = [
            smooth(row.tolist(), window=smooth_window)
            if row.numel() >= smooth_window
            else row.tolist()
            for row in groundtruth
        ]

        return {
            "pred_label": pred_smoothed,
            "groundtruth": gt_smoothed,
            "padding_mask": padding_mask,
        }

    def configure_optimizers(self) -> Any:
        """Configures optimizers and learning-rate schedulers to be used for training."""
        optim_cfg = dict(self.hparams.get("optim_cfg") or {})
        if "max_steps" not in optim_cfg and getattr(self, "_trainer", None) is not None:
            optim_cfg["max_steps"] = int(self.trainer.estimated_stepping_batches)
        return build_optimizer_config(
            self.numEstimator.parameters(),
            optimizer_factory=self.optimizer_factory,
            scheduler_factory=self.scheduler_factory,
            optim_cfg=optim_cfg,
            monitor="val/l1_dist",
            interval="step",
        )


if __name__ == "__main__":
    import hydra
    import omegaconf
    import rootutils

    root = rootutils.setup_root(__file__, pythonpath=True)
    cfg = omegaconf.OmegaConf.load(root / "configs" / "model" / "network.yaml")
    _ = hydra.utils.instantiate(cfg.numEstimatorModule)
