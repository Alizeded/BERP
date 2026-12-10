import inspect
from collections.abc import Iterable, Mapping
from typing import Any

import torch


def build_optimizer_config(
    parameters: Iterable[torch.nn.Parameter],
    optimizer_factory: Any,
    scheduler_factory: Any = None,
    optim_cfg: Mapping[str, Any] | None = None,
    monitor: str = "val/loss/total",
    interval: str = "epoch",
) -> dict[str, Any]:
    """Instantiate optimizer and optional scheduler with signature-filtered kwargs."""
    optimizer = optimizer_factory(parameters)
    if scheduler_factory is None:
        return {"optimizer": optimizer}

    cfg = dict(optim_cfg) if optim_cfg is not None else {}
    target = getattr(scheduler_factory, "func", scheduler_factory)
    bound_keywords = getattr(scheduler_factory, "keywords", {}) or {}
    if (
        (
            target is torch.optim.lr_scheduler.CosineAnnealingLR
            or getattr(target, "__name__", "") == "CosineAnnealingLR"
        )
        and "eta_min" not in cfg
        and "eta_min" not in bound_keywords
    ):
        cfg["eta_min"] = 1e-8

    try:
        sig = inspect.signature(scheduler_factory)
    except (TypeError, ValueError):
        sig = None

    if sig is not None:
        accepted = {
            name
            for name, param in sig.parameters.items()
            if name != "optimizer"
            and param.kind
            not in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            )
        }
        filtered_kwargs = {k: v for k, v in cfg.items() if k in accepted}
    else:
        filtered_kwargs = {}

    scheduler = scheduler_factory(optimizer, **filtered_kwargs)
    return {
        "optimizer": optimizer,
        "lr_scheduler": {
            "scheduler": scheduler,
            "monitor": monitor,
            "interval": interval,
            "frequency": 1,
        },
    }
