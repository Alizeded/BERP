from typing import Any

import pytest
import torch

from src.criterions.multi_task_regression import (
    MultiTaskRegressionCriterion,
    masked_temporal_mean,
    safe_pearson,
)
from src.network.checkpoint_compat import remap_legacy_checkpoint_state_dict
from src.network.components.parametric_predictor import ParametricPredictor
from src.network.models.room_parameter_estimator import (
    CANONICAL_E2E_TARGETS,
    HYBRID_TARGETS,
    SUPPORTED_FEAT_TYPES,
    RoomParameterEstimator,
)
from src.network.multi_task_regressor import MultiTaskRegressorModule
from src.network.task_adapters import MaskedFrameAdapter


def _build_tiny_estimator(
    *,
    targets: tuple[str, ...],
    feat_type: str = "mfcc",
    decoder_type: str = "parametric_predictor",
    ch_in: int = 32,
) -> RoomParameterEstimator:
    return RoomParameterEstimator(
        targets=targets,
        ch_in=ch_in,
        ch_out=1,
        num_layers=1,
        num_heads=2,
        embed_dim=32,
        ch_scale=2,
        dropout_prob=0.0,
        conv_feature_layers=((16, 10, 4), (16, 3, 2), (32, 3, 2)),
        feat_type=feat_type,
        decoder_type=decoder_type,
        num_layers_decoder=3,
        num_channels_decoder=16,
        kernel_size_decoder=3,
        dropout_decoder=0.0,
    )


@pytest.mark.parametrize(
    ("num_layers", "kernel_size"),
    [(1, 3), (2, 3), (3, 3), (4, 5)],
)
@pytest.mark.parametrize("seq_len", [45, 79, 120, 160])
def test_parametric_predictor_output_lengths_match_tensor_shapes(
    num_layers: int, kernel_size: int, seq_len: int
) -> None:
    """compute_output_lengths exactly matches the temporal dimension of forward()."""
    predictor = ParametricPredictor(
        in_dim=16,
        out_dim=1,
        num_layers=num_layers,
        num_channels=16,
        kernel_size=kernel_size,
        dropout_prob=0.0,
    )
    x = torch.randn(2, seq_len, 16)
    out = predictor(x)
    expected = predictor.compute_output_lengths(torch.tensor([seq_len, seq_len]))
    assert out.shape == (2, int(expected[0].item()))


def test_parametric_predictor_padding_mask_geometry() -> None:
    """compute_output_padding_mask marks padded suffixes True aligned to conv lengths."""
    predictor = ParametricPredictor(
        in_dim=16,
        out_dim=1,
        num_layers=3,
        num_channels=16,
        kernel_size=3,
        dropout_prob=0.0,
    )
    max_len = 79
    valid_lengths = torch.tensor([79, 51, 27])
    padding_mask = torch.arange(max_len).unsqueeze(0) >= valid_lengths.unsqueeze(1)

    x = torch.randn(3, max_len, 16)
    out = predictor(x)
    out_mask = predictor.compute_output_padding_mask(padding_mask, out.shape[1])
    assert out_mask is not None
    assert out_mask.shape == (3, out.shape[1])

    expected_out_lens = predictor.compute_output_lengths(valid_lengths)
    for idx, expected_len in enumerate(expected_out_lens.tolist()):
        assert not out_mask[idx, :expected_len].any()
        if expected_len < out.shape[1]:
            assert out_mask[idx, expected_len:].all()

    all_valid = torch.zeros(2, max_len, dtype=torch.bool)
    assert predictor.compute_output_padding_mask(None, out.shape[1]) is None
    assert predictor.compute_output_padding_mask(all_valid, out.shape[1]) is None


@pytest.mark.parametrize("feat_type", SUPPORTED_FEAT_TYPES)
@pytest.mark.parametrize("decoder_type", ["parametric_predictor", "linear"])
def test_room_parameter_estimator_featurizers_decoders_and_gradients(
    feat_type: str, decoder_type: str
) -> None:
    """All 5 featurizers and both decoders support masked batches and backward flow."""
    targets = ("sti", "tr")
    model = _build_tiny_estimator(
        targets=targets,
        feat_type=feat_type,
        decoder_type=decoder_type,
        ch_in=32,
    )
    model.train()

    if feat_type == "waveform":
        seq_len = 800
        source = torch.randn(2, seq_len)
        valid_len = 480
    else:
        seq_len = 48
        source = torch.randn(2, 32, seq_len)
        valid_len = 30

    padding_mask = torch.zeros(2, seq_len, dtype=torch.bool)
    padding_mask[1, valid_len:] = True

    out = model(source, padding_mask=padding_mask)
    assert set(out.keys()) == {
        "predictions",
        "padding_mask",
        "encoder_padding_mask",
        "encoder_out",
    }
    assert set(out["predictions"].keys()) == set(targets)

    out_mask = out["padding_mask"]
    assert out_mask is not None
    assert out_mask.shape == out["predictions"]["sti"].shape
    assert not out_mask[0].any()
    assert out_mask[1].any()

    loss = torch.stack([pred.sum() for pred in out["predictions"].values()]).sum()
    loss.backward()
    checked_modules = [
        ("layer_norm", model.layer_norm),
        ("encoder.layers", model.encoder.layers),
        ("predictors", model.predictors),
    ]
    if model.feature_extractor is not None:
        checked_modules.append(("feature_extractor", model.feature_extractor))
    if model.feat_proj is not None:
        checked_modules.append(("feat_proj", model.feat_proj))
    for prefix, mod in checked_modules:
        for name, param in mod.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Missing gradient on {prefix}.{name}"
                assert torch.isfinite(param.grad).all(), (
                    f"Non-finite gradient on {prefix}.{name}"
                )


@pytest.mark.parametrize(
    "targets",
    [
        ("sti",),
        ("tr", "volume"),
        HYBRID_TARGETS,
        CANONICAL_E2E_TARGETS,
    ],
)
def test_room_parameter_estimator_arbitrary_target_subsets(
    targets: tuple[str, ...],
) -> None:
    """RoomParameterEstimator constructs heads and predicts for arbitrary target subsets."""
    model = _build_tiny_estimator(targets=targets, feat_type="mfcc", ch_in=16)
    source = torch.randn(2, 16, 40)
    out = model(source)
    assert tuple(out["predictions"].keys()) == targets
    assert tuple(model.predictors.keys()) == targets
    for target in targets:
        assert out["predictions"][target].shape[0] == 2


def test_criterion_mask_invariance_and_pearson_protocol() -> None:
    """Padded frames never perturb masked_temporal_mean or train/val/test metrics."""
    targets = ("sti", "d50")
    padding_mask = torch.tensor(
        [
            [False, False, False, False, False],
            [False, False, False, True, True],
        ]
    )
    preds_clean = {
        "sti": torch.tensor([[0.2, 0.4, 0.6, 0.8, 1.0], [0.3, 0.5, 0.7, 0.0, 0.0]]),
        "d50": torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5], [0.4, 0.6, 0.8, 0.0, 0.0]]),
    }
    preds_perturbed = {
        k: v.clone() + padding_mask.float() * 1e6 for k, v in preds_clean.items()
    }
    gt = {
        "sti": torch.tensor([0.5, 0.6]),
        "d50": torch.tensor([0.3, 0.7]),
    }

    for key in targets:
        mean_clean = masked_temporal_mean(preds_clean[key], padding_mask)
        mean_perturbed = masked_temporal_mean(preds_perturbed[key], padding_mask)
        assert torch.allclose(mean_clean, mean_perturbed)

    train_crit = MultiTaskRegressionCriterion(targets=targets, phase="train")
    loss_clean = train_crit(preds_clean, gt, padding_mask)
    loss_pert = train_crit(preds_perturbed, gt, padding_mask)
    assert isinstance(loss_clean, dict) and isinstance(loss_pert, dict)
    for key in targets:
        assert torch.allclose(loss_clean[key], loss_pert[key])

    for phase in ("val", "test"):
        eval_crit = MultiTaskRegressionCriterion(targets=targets, phase=phase)
        l1_c, corr_c = eval_crit(preds_clean, gt, padding_mask)
        l1_p, corr_p = eval_crit(preds_perturbed, gt, padding_mask)
        for key in targets:
            assert torch.allclose(l1_c[key], l1_p[key])
            assert torch.allclose(corr_c[key], corr_p[key])

    # Paper Pearson protocol: .abs() on negative correlation, 0.0 when B=1 or zero std
    neg_corr = safe_pearson(
        torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([4.0, 3.0, 2.0, 1.0])
    )
    assert torch.isclose(neg_corr, torch.tensor(1.0), atol=1e-5)
    assert torch.isclose(
        safe_pearson(torch.tensor([1.0]), torch.tensor([2.0])), torch.tensor(0.0)
    )
    assert torch.isclose(
        safe_pearson(torch.ones(4), torch.arange(4, dtype=torch.float32)),
        torch.tensor(0.0),
    )


def test_norm_span_denormalization_and_canonical_predict_keys() -> None:
    """norm_span denormalizes eval/predict outputs and predict drops _hat and d50*100."""
    norm_span = {"tr": (0.1, 3.1), "d50": (0.0, 1.0)}
    eval_crit = MultiTaskRegressionCriterion(
        targets=("tr", "d50"), phase="test", norm_span=norm_span
    )
    preds = {
        "tr": torch.tensor([[0.5, 0.5], [0.0, 0.0]]),
        "d50": torch.tensor([[0.25, 0.25], [0.75, 0.75]]),
    }
    # Expected denormalized values: tr -> [1.6, 0.1], d50 -> [0.25, 0.75]
    gt = {
        "tr": torch.tensor([1.6, 0.1]),
        "d50": torch.tensor([0.25, 0.75]),
    }
    l1_losses, _ = eval_crit(preds, gt)
    assert torch.isclose(l1_losses["tr"], torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(l1_losses["d50"], torch.tensor(0.0), atol=1e-6)

    class _StubNet(torch.nn.Module):
        def forward(
            self, source: torch.Tensor, padding_mask: torch.Tensor | None = None
        ) -> dict[str, Any]:
            del source, padding_mask
            return {"predictions": preds, "padding_mask": None}

    adapter = MaskedFrameAdapter(targets=("tr", "d50"), norm_span=norm_span)
    out = adapter.predict(
        _StubNet(), {"net_input": {"source": torch.zeros(2, 4)}}, ("tr", "d50")
    )
    assert set(out.keys()) == {"tr", "d50"}
    assert "d50_hat" not in out
    assert torch.allclose(out["tr"], gt["tr"])
    assert torch.allclose(out["d50"], gt["d50"])


def _make_module(
    targets: tuple[str, ...], decoder_type: str = "parametric_predictor"
) -> MultiTaskRegressorModule:
    net = _build_tiny_estimator(
        targets=targets, feat_type="mfcc", decoder_type=decoder_type, ch_in=16
    )
    return MultiTaskRegressorModule(
        net=net,
        optimizer=lambda params: torch.optim.Adam(params, lr=1e-3),
        targets=targets,
    )


def test_legacy_checkpoint_remap_and_strict_load_roundtrip() -> None:
    """Legacy jointRegressor, rpRegressor, and regressor keys load strictly and accurately."""
    # 1) jointRegressor.parametric_predictor_* with legacy aliases & flat TorchMetrics keys
    e2e_targets = ("sti", "alcons", "tr", "dist_src")
    src_mod = _make_module(e2e_targets)
    canonical_sd = {k: v.clone() for k, v in src_mod.state_dict().items()}

    legacy_alias_reverse = {
        "dist_src": "distSrc",
        "tr": "t60",
        "alcons": "ALCONS",
        "sti": "sti",
    }
    joint_legacy_sd: dict[str, Any] = {
        "val_l1_tr": torch.tensor(0.1),
        "train_huber_loss": torch.tensor(0.2),
        "test_corrcoef_sti": torch.tensor(0.9),
    }
    for key, val in canonical_sd.items():
        if key.startswith("net.predictors."):
            _, _, tgt, rest = key.split(".", 3)
            alias = legacy_alias_reverse[tgt]
            joint_legacy_sd[f"jointRegressor.parametric_predictor_{alias}.{rest}"] = val
        elif key.startswith("net."):
            joint_legacy_sd[f"jointRegressor.{key.removeprefix('net.')}"] = val

    dst_mod = _make_module(e2e_targets)
    ckpt: dict[str, Any] = {"state_dict": joint_legacy_sd}
    dst_mod.on_load_checkpoint(ckpt)
    dst_mod.load_state_dict(ckpt["state_dict"], strict=True)
    for key, expected_tensor in canonical_sd.items():
        assert torch.equal(dst_mod.state_dict()[key], expected_tensor)

    # 2) rpRegressor.parametric_predictor.* for single-target checkpoints
    single_src = _make_module(("tr",))
    single_sd = {k: v.clone() for k, v in single_src.state_dict().items()}
    rp_legacy_sd: dict[str, Any] = {}
    for key, val in single_sd.items():
        if key.startswith("net.predictors.tr."):
            rest = key.removeprefix("net.predictors.tr.")
            rp_legacy_sd[f"rpRegressor.parametric_predictor.{rest}"] = val
        elif key.startswith("net."):
            rp_legacy_sd[f"rpRegressor.{key.removeprefix('net.')}"] = val

    single_dst = _make_module(("tr",))
    rp_ckpt: dict[str, Any] = {"state_dict": rp_legacy_sd}
    single_dst.on_load_checkpoint(rp_ckpt)
    single_dst.load_state_dict(rp_ckpt["state_dict"], strict=True)
    for key, expected_tensor in single_sd.items():
        assert torch.equal(single_dst.state_dict()[key], expected_tensor)

    # 3) regressor.decoder_* for encoder-only linear-decoder checkpoints
    lin_targets = ("tr", "dist_src")
    lin_src = _make_module(lin_targets, decoder_type="linear")
    lin_sd = {k: v.clone() for k, v in lin_src.state_dict().items()}
    lin_legacy_sd: dict[str, Any] = {}
    for key, val in lin_sd.items():
        if key.startswith("net.predictors."):
            _, _, tgt, rest = key.split(".", 3)
            alias = legacy_alias_reverse[tgt]
            lin_legacy_sd[f"regressor.decoder_{alias}.{rest}"] = val
        elif key.startswith("net."):
            lin_legacy_sd[f"regressor.{key.removeprefix('net.')}"] = val

    lin_dst = _make_module(lin_targets, decoder_type="linear")
    lin_ckpt: dict[str, Any] = {"state_dict": lin_legacy_sd}
    lin_dst.on_load_checkpoint(lin_ckpt)
    lin_dst.load_state_dict(lin_ckpt["state_dict"], strict=True)
    for key, expected_tensor in lin_sd.items():
        assert torch.equal(lin_dst.state_dict()[key], expected_tensor)

    # 4) Idempotency on canonical state_dicts
    idempotent = remap_legacy_checkpoint_state_dict(canonical_sd, targets=e2e_targets)
    assert set(idempotent.keys()) == set(canonical_sd.keys())
    for key, val in canonical_sd.items():
        assert torch.equal(idempotent[key], val)
