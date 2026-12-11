from typing import Any, cast

import hydra
import lightning as L
import rootutils
import torch
from lightning import Callback, LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src import utils  # noqa: E402
from src.training.lightning import trainer_batching_kwargs  # noqa: E402

log = utils.get_pylogger(__name__)

torch.set_float32_matmul_precision("high")


def build_task_objects(
    cfg: DictConfig, *, include_callbacks: bool = False
) -> dict[str, Any]:
    """Instantiate datamodule, model, loggers, optional callbacks, and trainer."""
    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)

    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    callbacks: list[Callback] = []
    if include_callbacks:
        log.info("Instantiating callbacks...")
        callbacks = utils.instantiate_callbacks(cfg.get("callbacks"))

    log.info("Instantiating loggers...")
    logger: list[Logger] = utils.instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer_kwargs: dict[str, Any] = {"logger": logger}
    if include_callbacks:
        trainer_kwargs["callbacks"] = callbacks
    trainer_kwargs.update(
        trainer_batching_kwargs(getattr(datamodule, "batching", None))
    )
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, **trainer_kwargs)

    object_dict: dict[str, Any] = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "logger": logger,
        "trainer": trainer,
    }
    if include_callbacks:
        object_dict["callbacks"] = callbacks

    if logger:
        log.info("Logging hyperparameters!")
        utils.log_hyperparameters(object_dict)

    return object_dict


@utils.task_wrapper
def train(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train a model and optionally evaluate the best checkpoint on the test split.

    :param cfg: A DictConfig configuration composed by Hydra.
    :return: A tuple of merged metrics and instantiated objects.
    """
    if cfg.get("seed") is not None:
        L.seed_everything(cfg.seed, workers=True)

    object_dict = build_task_objects(cfg, include_callbacks=True)
    datamodule: LightningDataModule = object_dict["datamodule"]
    model: LightningModule = object_dict["model"]
    trainer: Trainer = object_dict["trainer"]

    if cfg.get("compile"):
        log.info("Compiling model!")
        model = cast(LightningModule, torch.compile(model))
        object_dict["model"] = model

    if cfg.get("train"):
        log.info("Starting training!")
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path"))

    train_metrics = dict(trainer.callback_metrics)

    if cfg.get("test"):
        log.info("Starting testing!")
        ckpt_path: str | None = (
            getattr(trainer.checkpoint_callback, "best_model_path", None) or None
        )
        if ckpt_path is None:
            log.warning("Best ckpt not found! Using current weights for testing...")
        trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path)
        log.info(f"Best ckpt path: {ckpt_path}")

    test_metrics = dict(trainer.callback_metrics)
    metric_dict = {**train_metrics, **test_metrics}

    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> float | None:
    """Main entry point for training."""
    utils.extras(cfg)
    metric_dict, _ = train(cfg)
    return utils.get_metric_value(
        metric_dict=metric_dict, metric_name=cfg.get("optimized_metric")
    )


if __name__ == "__main__":
    main()
