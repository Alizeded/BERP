from pathlib import Path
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
def predict(cfg: DictConfig) -> tuple[Any, dict[str, Any]]:
    """Run inference on the configured datamodule and save predictions to ``cfg.pred_path``.

    :param cfg: A DictConfig configuration composed by Hydra.
    :return: A tuple of predictions and instantiated objects.
    """
    ckpt_path: str | None = cfg.get("ckpt_path") or None
    if ckpt_path is None:
        log.warning("No `ckpt_path` provided; running prediction with current weights.")

    object_dict = build_task_objects(cfg, include_callbacks=False)
    datamodule: LightningDataModule = object_dict["datamodule"]
    model: LightningModule = object_dict["model"]
    trainer: Trainer = object_dict["trainer"]

    log.info("Starting predictions!")
    predictions = trainer.predict(
        model=model, datamodule=datamodule, ckpt_path=ckpt_path
    )

    pred_path: str | None = cfg.get("pred_path") or None
    if pred_path is not None:
        out_path = Path(pred_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(predictions, out_path)
        log.info(f"Saved predictions to {out_path}")

    return predictions, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="inference.yaml")
def main(cfg: DictConfig) -> None:
    """Main entry point for inference."""
    utils.extras(cfg)
    predict(cfg)


if __name__ == "__main__":
    main()
