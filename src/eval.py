from typing import Any

import hydra
import rootutils
import torch
from lightning import LightningDataModule, LightningModule, Trainer
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src import utils  # noqa: E402
from src.train import build_task_objects  # noqa: E402

log = utils.get_pylogger(__name__)

torch.set_float32_matmul_precision("high")


@utils.task_wrapper
def evaluate(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate a checkpoint on the configured datamodule test split.

    :param cfg: A DictConfig configuration composed by Hydra.
    :return: A tuple of test metrics and instantiated objects.
    """
    ckpt_path: str | None = cfg.get("ckpt_path") or None
    if ckpt_path is None:
        raise ValueError("`cfg.ckpt_path` must be specified for evaluation.")

    object_dict = build_task_objects(cfg, include_callbacks=False)
    datamodule: LightningDataModule = object_dict["datamodule"]
    model: LightningModule = object_dict["model"]
    trainer: Trainer = object_dict["trainer"]

    log.info("Starting testing!")
    trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path)

    return dict(trainer.callback_metrics), object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="eval.yaml")
def main(cfg: DictConfig) -> None:
    """Main entry point for evaluation."""
    utils.extras(cfg)
    evaluate(cfg)


if __name__ == "__main__":
    main()
