import importlib.util
from pathlib import Path
from typing import Any

import hydra
import pytest
import yaml
from hydra import compose, initialize
from lightning import LightningDataModule, LightningModule

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
MODEL_NAMES = sorted(p.stem for p in (CONFIGS_DIR / "model").glob("*.yaml"))
DATA_NAMES = sorted(p.stem for p in (CONFIGS_DIR / "data").glob("*.yaml"))


def _extract_targets(node: Any) -> list[str]:
    targets: list[str] = []
    if isinstance(node, dict):
        if "_target_" in node:
            targets.append(str(node["_target_"]))
        for value in node.values():
            targets.extend(_extract_targets(value))
    elif isinstance(node, list):
        for item in node:
            targets.extend(_extract_targets(item))
    return targets


def _discover_yaml_targets() -> list[tuple[str, str]]:
    discovered: list[tuple[str, str]] = []
    for yaml_path in sorted(CONFIGS_DIR.rglob("*.yaml")):
        rel_path = yaml_path.relative_to(CONFIGS_DIR).as_posix()
        content = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        for target in _extract_targets(content):
            discovered.append((rel_path, target))
    return discovered


YAML_TARGETS = _discover_yaml_targets()


@pytest.mark.parametrize(
    ("rel_path", "target"),
    YAML_TARGETS,
    ids=[f"{rel}::{tgt}" for rel, tgt in YAML_TARGETS],
)
def test_all_config_targets_import_cleanly(rel_path: str, target: str) -> None:
    """Every _target_ in configs/ resolves cleanly to a callable class or function."""
    if rel_path == "logger/aim.yaml" and importlib.util.find_spec("aim") is None:
        assert target == "aim.pytorch_lightning.AimLogger"
        return

    resolved = hydra.utils.get_method(target)
    assert callable(resolved), f"{rel_path}: {target!r} is not callable"


def test_expected_model_and_data_config_counts() -> None:
    """Verify full inventory of 17 model presets and 11 data presets."""
    assert len(MODEL_NAMES) == 17, f"Unexpected model configs: {MODEL_NAMES}"
    assert len(DATA_NAMES) == 11, f"Unexpected data configs: {DATA_NAMES}"


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_all_model_configs_compose_and_instantiate_offline(model_name: str) -> None:
    """Every model preset composes with train.yaml and instantiates cleanly offline."""
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train.yaml", overrides=[f"model={model_name}"])
        model = hydra.utils.instantiate(cfg.model)
    assert isinstance(model, LightningModule)


def test_berp_single_target_override_resolves_cleanly() -> None:
    """berp_single uses oc.select interpolation without special-case Python wrappers."""
    with initialize(version_base="1.3", config_path="../configs"):
        default_cfg = compose(config_name="train.yaml", overrides=["model=berp_single"])
        default_model = hydra.utils.instantiate(default_cfg.model)
        assert default_model.targets == ("sti",)
        assert default_model.net.targets == ("sti",)

        override_cfg = compose(
            config_name="train.yaml",
            overrides=["model=berp_single", "+single_target=tr"],
        )
        override_model = hydra.utils.instantiate(override_cfg.model)
        assert override_model.targets == ("tr",)
        assert override_model.net.targets == ("tr",)
        assert list(override_cfg.data.targets) == ["tr"]


@pytest.mark.parametrize("data_name", DATA_NAMES)
def test_all_data_configs_compose_and_instantiate_offline(data_name: str) -> None:
    """Every data preset composes with train.yaml and instantiates without disk datasets."""
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train.yaml", overrides=[f"data={data_name}"])
        datamodule = hydra.utils.instantiate(cfg.data)
    assert isinstance(datamodule, LightningDataModule)


@pytest.mark.parametrize("config_name", ["train.yaml", "eval.yaml", "inference.yaml"])
def test_entrypoint_configs_compose_cleanly(config_name: str) -> None:
    """Top-level train, eval, and inference YAML configs compose cleanly."""
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name=config_name)
    assert cfg.model._target_
    assert cfg.data._target_


def test_occupancy_experiment_composes_and_instantiates() -> None:
    """experiment=occupancy composes and instantiates NumOccEstimator + MixedSpeechDataModule."""
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train.yaml", overrides=["experiment=occupancy"])
        model = hydra.utils.instantiate(cfg.model)
        datamodule = hydra.utils.instantiate(cfg.data)
    assert isinstance(model, LightningModule)
    assert isinstance(datamodule, LightningDataModule)
    assert cfg.monitor_metric == "val/accuracy_best"
