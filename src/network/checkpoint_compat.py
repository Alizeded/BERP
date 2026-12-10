from collections.abc import Sequence
from typing import Any

LEGACY_TARGET_ALIASES: dict[str, str] = {
    "distSrc": "dist_src",
    "t60": "tr",
    "T60": "tr",
    "ALCONS": "alcons",
    "distRcv": "dist_src",
    "volume_log10": "volume",
}

LEGACY_METRIC_PREFIXES: tuple[str, ...] = (
    "train_huber_",
    "train_loss_",
    "val_l1_",
    "val_loss_",
    "val_corrcoef_",
    "test_l1_",
    "test_loss_",
    "test_corrcoef_",
)


def _canonicalize_target(raw_name: str) -> str:
    return LEGACY_TARGET_ALIASES.get(raw_name, raw_name)


def _remap_key(key: str, default_single_target: str) -> str:
    if key.startswith("jointRegressor.parametric_predictor_"):
        suffix = key.removeprefix("jointRegressor.parametric_predictor_")
        raw_name, rest = suffix.split(".", 1)
        return f"net.predictors.{_canonicalize_target(raw_name)}.{rest}"

    if key.startswith("jointRegressor."):
        return f"net.{key.removeprefix('jointRegressor.')}"

    if key.startswith("rpRegressor.parametric_predictor."):
        rest = key.removeprefix("rpRegressor.parametric_predictor.")
        return f"net.predictors.{default_single_target}.{rest}"

    if key.startswith("rpRegressor."):
        return f"net.{key.removeprefix('rpRegressor.')}"

    if key.startswith("regressor.decoder_"):
        suffix = key.removeprefix("regressor.decoder_")
        raw_name, rest = suffix.split(".", 1)
        return f"net.predictors.{_canonicalize_target(raw_name)}.{rest}"

    if key.startswith("regressor."):
        return f"net.{key.removeprefix('regressor.')}"

    if key.startswith("rirRegressor."):
        return f"net.{key.removeprefix('rirRegressor.')}"

    return key


def remap_legacy_checkpoint_state_dict(
    state_dict: dict[str, Any],
    targets: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Translate legacy BERP checkpoint state_dict keys into canonical ``net.*`` keys.

    Idempotent on canonical checkpoints and filters out legacy flat TorchMetrics
    state keys so published checkpoints load into :class:`MultiTaskRegressorModule`.
    """
    default_single_target = _canonicalize_target(targets[0]) if targets else "tr"
    remapped: dict[str, Any] = {}

    for key, value in state_dict.items():
        if key.startswith(LEGACY_METRIC_PREFIXES):
            continue

        new_key = _remap_key(key, default_single_target)
        if new_key == key:
            remapped[new_key] = value
        else:
            remapped.setdefault(new_key, value)

    return remapped
