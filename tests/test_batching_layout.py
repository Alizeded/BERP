import os
from collections import Counter

import pytest
import torch

from src.data.batch_layout import BatchLayout
from src.data.collators import collate_sequences
from src.training.samplers import (
    DynamicBatchSampler,
    LengthBucketSampler,
    batch_with_constraints,
)


@pytest.mark.parametrize("packed", [False, True])
def test_layout_collation_and_round_trip(packed):
    samples = [torch.arange(10).reshape(2, 5), torch.ones(2, 2, dtype=torch.long)]
    data, layout = collate_sequences(samples, max_length=4, packed=packed)
    assert layout.seq_lens == (4, 2)
    assert layout.packed == packed
    assert layout.offsets == (0, 4, 6)
    assert layout.cu_seqlens().tolist() == [0, 4, 6]
    assert layout.position_indices().tolist() == [0, 1, 2, 3, 0, 1]
    assert layout.padded_indices().tolist() == [0, 1, 2, 3, 4, 5]
    assert layout.padding_mask().tolist() == [[False] * 4, [False, False, True, True]]
    time_major = data if packed else data.transpose(1, 2)
    flat = time_major if packed else layout.pack(time_major)
    assert torch.equal(flat, torch.cat([samples[0][:, :4].T, samples[1].T]))
    assert torch.equal(layout.as_packed().unpack(flat), layout.unpack(flat))
    assert torch.equal(layout.pack(layout.unpack(flat)), flat)


def test_layout_empty_and_invalid_lengths():
    with pytest.raises(ValueError):
        BatchLayout((4, -1), packed=True)
    with pytest.raises(ValueError):
        BatchLayout((4, 2), packed=False, padded_width=3)
    with pytest.raises(ValueError):
        collate_sequences([], max_length=4, packed=True)
    with pytest.raises(ValueError, match="right-padded"):
        BatchLayout.from_padding_mask(torch.tensor([[False, True, False]]), 1, 3)


@pytest.mark.parametrize("method", ["max_length", "real_length"])
@pytest.mark.parametrize("multiple", [1, 2, 4])
def test_constraints_cover_all_samples_and_never_overflow(method, multiple):
    sizes = [1, 1, 5, 6, 1, 4, 3, 2, 6, 2, 3, 1, 7]
    indices = list(range(len(sizes)))
    batches = batch_with_constraints(
        indices,
        sizes,
        max_tokens=10,
        max_sentences=5,
        token_count_method=method,
        required_batch_size_multiple=multiple,
    )
    assert [i for batch in batches for i in batch] == indices
    for batch in batches:
        lengths = [sizes[i] for i in batch]
        assert len(batch) <= 5
        assert (
            max(lengths) * len(lengths) if method == "max_length" else sum(lengths)
        ) <= 10
        assert len(batch) < multiple or len(batch) % multiple == 0


def test_bucket_epoch_order_is_reproducible():
    sizes = list(range(1, 33))
    sampler = LengthBucketSampler(sizes, bucket_size=4, seed=19)
    first = list(sampler)
    assert sorted(first) == list(range(32))
    assert all(
        max(group) - min(group) == 3
        for group in (first[i : i + 4] for i in range(0, 32, 4))
    )
    sampler.set_epoch(1)
    second = list(sampler)
    assert second != first
    assert second == list(sampler)
    sampler.set_epoch(0)
    assert list(sampler) == first


def test_distributed_plan_has_equal_steps_and_no_dropped_samples():
    sizes = [1, 2, 4, 5, 7, 8, 9, 2, 3, 4, 1, 5]
    rank_batches = []
    for rank in range(3):
        sampler = DynamicBatchSampler(
            LengthBucketSampler(sizes, bucket_size=4, seed=8),
            max_tokens=12,
            max_sentences=4,
            rank=rank,
            world_size=3,
        )
        n = len(sampler)
        batches = list(sampler)
        assert n == len(batches) > 0
        rank_batches.append(batches)
        assert all(len(b) * max(sizes[i] for i in b) <= 12 for b in batches)
    assert len({len(b) for b in rank_batches}) == 1
    counts = Counter(i for rank in rank_batches for batch in rank for i in batch)
    assert set(counts) == set(range(len(sizes)))
    assert max(counts.values()) == 1


def test_weighted_sampling_preserves_draws_and_is_deterministic():
    sampler = LengthBucketSampler(
        [1, 2, 3, 4],
        bucket_size=2,
        seed=1,
        weights=[0.0, 0.0, 0.0, 1.0],
        replacement=True,
    )
    assert list(sampler) == [3, 3, 3, 3]
    sampler.set_epoch(1)
    assert list(sampler) == [3, 3, 3, 3]


@pytest.mark.parametrize("packed", [False, True])
def test_reverb_dynamic_loader_matches_actual_lengths(
    tmp_path, reverb_corpus_factory, packed
):
    from src.data.reverb_datamodule import ReverbSpeechDataModule

    corpus = reverb_corpus_factory(
        tmp_path,
        num_syn_train=5,
        num_real_train=0,
        sample_lengths=(16000, 12800, 8000, 9600, 14000),
    )
    dm = ReverbSpeechDataModule(
        sources=corpus["sources_syn"],
        targets=("tr",),
        feat_type="mfcc",
        n_bins=16,
        batch_size=3,
        num_workers=0,
        max_sample_len=15000,
        collation="packed" if packed else "padded",
        batching={"mode": "dynamic", "max_tokens": 100, "bucket_size": 2, "seed": 5},
    )
    assert dm.data_train is None
    dm.setup("fit")
    loader = dm.train_dataloader()
    assert len(loader) == len(list(loader.batch_sampler))
    samples = 0
    for batch in loader:
        layout = batch["net_input"]["layout"]
        assert layout.packed == packed
        assert (
            layout.num_elements if packed else layout.batch_size * layout.max_seq_len
        ) <= 100
        assert layout.batch_size == batch["groundtruth"]["tr"].shape[0]
        samples += layout.batch_size
    assert samples == 5


def test_mixed_packed_layout_tracks_both_audio_and_targets(
    tmp_path, mixed_corpus_factory
):
    from src.data.mixed_speech_datamodule import MixedSpeechDataModule

    data = mixed_corpus_factory(
        tmp_path, num_samples=2, sample_lengths=(16000, 12800), num_classes=4
    )
    dm = MixedSpeechDataModule(
        raw_path="mixed_speech_uniform.data/reverb_mixed",
        test_path="mixed_speech.data/reverb_mixed",
        label_path="mixed_speech_label_uniform.data",
        label_test_path="mixed_speech_label.data",
        data_dir=str(data),
        batch_size=2,
        shuffle=False,
        feat_type="mfcc",
        n_bins=16,
        num_workers=0,
        collation="packed",
        batching={"mode": "dynamic", "max_tokens": 200},
    )
    dm.setup("fit")
    batch = next(iter(dm.train_dataloader()))
    src_layout = batch["net_input"]["layout"]
    tgt_layout = batch["groundtruth"]["target_layout"]
    assert src_layout.packed and tgt_layout.packed
    assert src_layout.batch_size == tgt_layout.batch_size == 2
    assert batch["net_input"]["source"].shape == (src_layout.num_elements, 16)
    assert batch["groundtruth"]["target"].shape == (tgt_layout.num_elements,)


@pytest.mark.parametrize("feat_type", ["mfcc", "waveform"])
@pytest.mark.parametrize("decoder_type", ["linear", "parametric_predictor"])
def test_room_model_packed_matches_padded_and_preserves_boundaries(
    feat_type, decoder_type
):
    from src.network.models.room_parameter_estimator import RoomParameterEstimator

    torch.manual_seed(7)
    model = RoomParameterEstimator(
        targets=("tr",),
        ch_in=8,
        embed_dim=16,
        num_heads=2,
        num_layers=2,
        ch_scale=2,
        dropout_prob=0.0,
        feat_type=feat_type,
        decoder_type=decoder_type,
        conv_feature_layers=((8, 5, 2), (16, 3, 2)),
        num_layers_decoder=3,
        num_channels_decoder=8,
        dropout_decoder=0.0,
    ).eval()
    samples = (
        [torch.randn(40), torch.randn(28)]
        if feat_type == "waveform"
        else [torch.randn(8, 40), torch.randn(8, 28)]
    )
    padded, layout = collate_sequences(samples, max_length=40)
    flat, packed_layout = collate_sequences(samples, max_length=40, packed=True)
    padded_out = model(padded, layout=layout)
    packed_out = model(flat, layout=packed_layout)
    result_layout = packed_out["layout"]
    assert result_layout.packed
    assert result_layout.seq_lens == padded_out["layout"].seq_lens
    expected = padded_out["layout"].pack(padded_out["predictions"]["tr"])
    torch.testing.assert_close(
        packed_out["predictions"]["tr"], expected, atol=2e-5, rtol=2e-4
    )

    # Changing another utterance must not affect the first utterance's valid outputs.
    perturbed, _ = collate_sequences(
        [samples[0], samples[1] * 100], max_length=40, packed=True
    )
    changed = model(perturbed, layout=packed_layout)["predictions"]["tr"]
    first_len = result_layout.seq_lens[0]
    torch.testing.assert_close(
        packed_out["predictions"]["tr"][:first_len], changed[:first_len]
    )
    packed_out["predictions"]["tr"].square().mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
        and p is not model.encoder.layer_norm.weight
        and p is not model.encoder.layer_norm.bias
    )


def test_packed_regression_loss_and_pooling_equivalent():
    from src.criterions.multi_task_regression import (
        MultiTaskRegressionCriterion,
        masked_temporal_mean,
    )

    pred = torch.tensor([[0.2, 0.4, 0.6], [0.5, 0.7, 8000.0]])
    layout = BatchLayout((3, 2))
    packed = layout.pack(pred)
    gt = {"tr": torch.tensor([0.6, 0.3])}
    torch.testing.assert_close(
        masked_temporal_mean(packed, layout=layout.as_packed()),
        masked_temporal_mean(pred, layout=layout),
    )
    for phase in ("train", "val", "test"):
        criterion = MultiTaskRegressionCriterion(("tr",), phase=phase)
        padded_result = criterion({"tr": pred}, gt, layout=layout)
        packed_result = criterion({"tr": packed}, gt, layout=layout.as_packed())
        torch.testing.assert_close(padded_result, packed_result)


def test_packed_occupancy_logits_match_padded():
    from src.network.models.numEstimator import NumOccEstimator

    torch.manual_seed(4)
    model = NumOccEstimator(
        ch_in=8,
        ch_out=4,
        num_layers=1,
        num_heads=2,
        embed_dim=16,
        ch_scale=2,
        dropout_prob=0.0,
        feat_type="mfcc",
    ).eval()
    samples = [torch.randn(8, 16), torch.randn(8, 10)]
    x, layout = collate_sequences(samples, max_length=16)
    packed, packed_layout = collate_sequences(samples, max_length=16, packed=True)
    padded_out = model(x, layout=layout)
    packed_out = model(packed, layout=packed_layout)
    torch.testing.assert_close(packed_out["logits"], layout.pack(padded_out["logits"]))
    torch.testing.assert_close(
        model.get_logits(packed_out), model.get_logits(padded_out)
    )


def test_dynamic_packed_lightning_lifecycle(tmp_path, reverb_corpus_factory):
    from lightning import Trainer

    from src.data.reverb_datamodule import ReverbSpeechDataModule
    from src.network.models.room_parameter_estimator import RoomParameterEstimator
    from src.network.multi_task_regressor import MultiTaskRegressorModule

    corpus = reverb_corpus_factory(
        tmp_path,
        num_syn_train=7,
        num_real_train=0,
        num_val=2,
        num_test=2,
        sample_lengths=(15872, 15872, 9216, 9216, 9216, 9216, 17664),
    )
    dm = ReverbSpeechDataModule(
        sources=corpus["sources_syn"],
        targets=("tr",),
        feat_type="mfcc",
        n_bins=16,
        batch_size=3,
        num_workers=0,
        collation="packed",
        batching={"mode": "dynamic", "max_tokens": 100, "bucket_size": 7, "seed": 0},
    )
    net = RoomParameterEstimator(
        targets=("tr",),
        ch_in=16,
        embed_dim=16,
        num_heads=2,
        num_layers=1,
        ch_scale=2,
        dropout_prob=0.0,
        feat_type="mfcc",
        decoder_type="linear",
    )
    module = MultiTaskRegressorModule(
        net=net,
        optimizer=lambda params: torch.optim.Adam(params, lr=1e-3),
        targets=("tr",),
    )
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=2,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        reload_dataloaders_every_n_epochs=1,
        use_distributed_sampler=False,
        default_root_dir=tmp_path,
    )
    dm.setup("fit")
    plan = dm.train_dataloader().batch_sampler
    assert isinstance(plan, DynamicBatchSampler)
    counts = []
    for epoch in range(2):
        plan.set_epoch(epoch)
        counts.append(len(plan))
    assert counts[0] != counts[1]
    expected_steps = sum(counts)
    trainer.fit(module, datamodule=dm)
    assert trainer.global_step == expected_steps
    trainer.validate(module, datamodule=dm)
    trainer.test(module, datamodule=dm)
    predictions = trainer.predict(module, datamodule=dm)
    assert predictions[0]["tr"].shape == (2,)


def test_layout_round_trip_gradients():
    layout = BatchLayout((3, 1), packed=True, padded_width=4)
    x = torch.randn(4, 8, requires_grad=True)
    padded = layout.unpack(x)
    layout.pack(padded).sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    assert padded.shape == (2, 4, 8)
    assert layout.padded_indices().tolist() == [0, 1, 2, 4]


def test_packed_occupancy_lightning_lifecycle(tmp_path, mixed_corpus_factory):
    from functools import partial

    from lightning import Trainer

    from src.data.mixed_speech_datamodule import MixedSpeechDataModule
    from src.network.models.numEstimator import NumOccEstimator
    from src.network.numEstimator_module import numEstimatorModule
    from src.optimize.scheduler.tri_stage_lr_scheduler import TriStageLRScheduler

    data = mixed_corpus_factory(
        tmp_path, num_samples=2, sample_lengths=(16000, 12800), num_classes=4
    )
    dm = MixedSpeechDataModule(
        raw_path="mixed_speech_uniform.data/reverb_mixed",
        test_path="mixed_speech.data/reverb_mixed",
        label_path="mixed_speech_label_uniform.data",
        label_test_path="mixed_speech_label.data",
        data_dir=str(data),
        batch_size=2,
        shuffle=False,
        feat_type="mfcc",
        n_bins=16,
        num_workers=0,
        collation="packed",
        batching={"mode": "dynamic", "max_tokens": 100},
    )
    module = numEstimatorModule(
        net=NumOccEstimator(
            ch_in=16,
            ch_out=4,
            num_layers=1,
            num_heads=2,
            embed_dim=16,
            ch_scale=2,
            dropout_prob=0.0,
            feat_type="mfcc",
        ),
        optimizer=partial(torch.optim.Adam, lr=1e-3),
        scheduler=partial(TriStageLRScheduler),
        optim_cfg={
            "init_lr": 1e-6,
            "peak_lr": 1e-3,
            "final_lr_scale": 0.1,
            "smooth_window": 8,
        },
    )
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=2,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        reload_dataloaders_every_n_epochs=1,
        use_distributed_sampler=False,
        default_root_dir=tmp_path,
    )
    trainer.fit(module, datamodule=dm)
    assert trainer.global_step == 4
    trainer.validate(module, datamodule=dm)
    trainer.test(module, datamodule=dm)
    predictions = trainer.predict(module, datamodule=dm)
    assert len(predictions[0]["pred_label"]) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("decoder_type", ["linear", "parametric_predictor"])
def test_cuda_packed_model_forward_backward(decoder_type):
    from src.network.models.room_parameter_estimator import RoomParameterEstimator

    torch.manual_seed(9)
    model = (
        RoomParameterEstimator(
            targets=("tr",),
            ch_in=8,
            embed_dim=32,
            num_heads=2,
            num_layers=1,
            ch_scale=2,
            dropout_prob=0.1,
            feat_type="mfcc",
            decoder_type=decoder_type,
            num_layers_decoder=3,
            num_channels_decoder=16,
            dropout_decoder=0.1,
        )
        .cuda()
        .eval()
    )
    samples = [torch.randn(8, 40, device="cuda"), torch.randn(8, 28, device="cuda")]
    padded, layout = collate_sequences(samples, max_length=40)
    packed, packed_layout = collate_sequences(samples, max_length=40, packed=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        packed_result = model(packed, layout=packed_layout)
        padded_result = model(padded, layout=layout)
        packed_out = packed_result["predictions"]["tr"]
        padded_out = padded_result["predictions"]["tr"]
        loss = packed_out.float().square().mean()
    torch.testing.assert_close(
        packed_out.float(),
        padded_result["layout"].pack(padded_out).float(),
        atol=0.025,
        rtol=0.04,
    )
    loss.backward()
    assert model.feat_proj.weight.grad is not None
    assert torch.isfinite(model.feat_proj.weight.grad).all()

    model.train()
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = (
            model(packed, layout=packed_layout)["predictions"]["tr"]
            .float()
            .square()
            .mean()
        )
    loss.backward()
    assert torch.isfinite(loss)


@pytest.mark.skipif(
    os.environ.get("BERP_TEST_DDP") != "1", reason="opt-in local multiprocess test"
)
def test_dynamic_ddp_epoch_lengths(tmp_path, reverb_corpus_factory):
    from functools import partial

    from lightning import Callback, Trainer

    from src.data.reverb_datamodule import ReverbSpeechDataModule
    from src.network.models.room_parameter_estimator import RoomParameterEstimator
    from src.network.multi_task_regressor import MultiTaskRegressorModule

    # Forking after threaded PyTorch work can deadlock the child processes.
    torch.set_num_threads(1)

    class CheckRankPlan(Callback):
        def on_train_start(self, trainer, pl_module):
            import torch.distributed as dist

            from src.training.loss_normalization import distributed_rmse

            scale = trainer.global_rank + 1
            param = torch.tensor(2.0, requires_grad=True)
            pred = param.expand(scale) * scale
            loss = distributed_rmse(pred, torch.zeros_like(pred))
            gradient = torch.autograd.grad(loss, param)[0]
            dist.all_reduce(gradient)
            gradient /= trainer.world_size
            torch.testing.assert_close(loss, torch.sqrt(torch.tensor(12.0)))
            torch.testing.assert_close(gradient, torch.sqrt(torch.tensor(3.0)))

        def on_train_epoch_start(self, trainer, pl_module):
            sampler = trainer.train_dataloader.batch_sampler
            assert isinstance(sampler, DynamicBatchSampler)
            assert sampler.rank == trainer.global_rank
            assert sampler.world_size == 2
            self.start = trainer.global_step
            self.steps = len(sampler)

        def on_train_epoch_end(self, trainer, pl_module):
            assert trainer.global_step - self.start == self.steps > 0

    corpus = reverb_corpus_factory(
        tmp_path,
        num_syn_train=7,
        num_real_train=0,
        num_val=4,
        sample_lengths=(15872, 15872, 9216, 9216, 9216, 9216, 17664),
    )
    dm = ReverbSpeechDataModule(
        sources=corpus["sources_syn"],
        targets=("tr",),
        feat_type="mfcc",
        n_bins=16,
        batch_size=3,
        num_workers=0,
        collation="packed",
        batching={"mode": "dynamic", "max_tokens": 100, "bucket_size": 7, "seed": 0},
    )
    module = MultiTaskRegressorModule(
        net=RoomParameterEstimator(
            targets=("tr",),
            ch_in=16,
            embed_dim=16,
            num_heads=2,
            num_layers=1,
            ch_scale=2,
            dropout_prob=0.0,
            feat_type="mfcc",
            decoder_type="linear",
        ),
        optimizer=partial(torch.optim.Adam, lr=1e-3),
        targets=("tr",),
    )
    trainer = Trainer(
        accelerator="cpu",
        devices=2,
        strategy="ddp_fork_find_unused_parameters_true",
        max_epochs=2,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        reload_dataloaders_every_n_epochs=1,
        use_distributed_sampler=False,
        default_root_dir=tmp_path,
        callbacks=[CheckRankPlan()],
    )
    trainer.fit(module, datamodule=dm)


def test_distributed_rmse_single_process_matches_reference():
    from src.training.loss_normalization import distributed_rmse

    pred = torch.tensor([1.0, 2.0, 4.0], requires_grad=True)
    target = torch.tensor([0.0, 3.0, 2.0])
    actual = distributed_rmse(pred, target)
    expected = ((pred - target).square().mean() + 1e-8).sqrt()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, pred)[0], torch.autograd.grad(expected, pred)[0]
    )


def test_hybrid_criterion_resolves_packed_layout_from_model_output():
    from src.criterions.hybrid_ssir_eval import HybridSSIREvalAdapter

    layout = BatchLayout((3, 2))
    preds = {
        "Th": torch.tensor([[0.1, 0.1, 0.1], [0.2, 0.2, 0.0]]),
        "Tt": torch.tensor([[0.5, 0.5, 0.5], [0.6, 0.6, 0.0]]),
        "volume": torch.tensor([[2.0, 2.0, 2.0], [3.0, 3.0, 0.0]]),
        "dist_src": torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 0.0]]),
    }
    gt = {"volume": torch.tensor([1.8, 3.1]), "dist_src": torch.tensor([2.0, 4.5])}
    criterion = HybridSSIREvalAdapter(iter_times=0, max_workers=1)
    expected = criterion(
        {"predictions": preds, "padding_mask": layout.padding_mask()}, gt
    )
    actual = criterion(
        {
            "predictions": {k: layout.pack(v) for k, v in preds.items()},
            "layout": layout.as_packed(),
        },
        gt,
    )
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("packed", [False, True])
def test_single_valid_frame_can_train(packed):
    from src.network.models.room_parameter_estimator import RoomParameterEstimator

    model = RoomParameterEstimator(
        targets=("tr",),
        ch_in=8,
        embed_dim=16,
        num_heads=2,
        num_layers=1,
        ch_scale=2,
        dropout_prob=0.0,
        feat_type="mfcc",
        decoder_type="linear",
    ).train()
    x, layout = collate_sequences([torch.randn(8, 1)], max_length=1, packed=packed)
    loss = model(x, layout=layout)["predictions"]["tr"].square().mean()
    loss.backward()
    assert torch.isfinite(loss)


def test_null_seed_defaults_to_shared_zero():
    from src.training.samplers import BatchingConfig

    assert BatchingConfig(seed=None).seed == 0


def test_layout_survives_lightning_fsdp_precision_conversion():
    import pickle

    from lightning.pytorch.plugins.precision.fsdp import FSDPPrecision

    layout = BatchLayout((3, 2), packed=True)
    batch = {"net_input": {"source": torch.ones(5, 8), "layout": layout}}
    converted = FSDPPrecision("bf16-true").convert_input(batch)
    assert converted["net_input"]["source"].dtype == torch.bfloat16
    assert converted["net_input"]["layout"] is layout
    restored = pickle.loads(pickle.dumps(layout))
    assert restored.seq_lens == layout.seq_lens
    assert restored.packed == layout.packed


def test_weighted_bucketing_preserves_draw_windows():
    weights = [1.0, 8.0, 2.0, 16.0, 4.0, 32.0]
    sizes = [10, 20, 30, 40, 50, 60]
    raw = LengthBucketSampler(sizes, bucket_size=0, seed=13, weights=weights)
    bucketed = LengthBucketSampler(sizes, bucket_size=2, seed=13, weights=weights)
    draws, ordered = list(raw), list(bucketed)
    for i in range(0, len(sizes), 2):
        assert sorted(draws[i : i + 2]) == sorted(ordered[i : i + 2])
        assert [sizes[j] for j in ordered[i : i + 2]] == sorted(
            [sizes[j] for j in ordered[i : i + 2]], reverse=True
        )


def test_lightning_batching_trainer_options():
    from src.training.lightning import trainer_batching_kwargs
    from src.training.samplers import BatchingConfig

    assert trainer_batching_kwargs(BatchingConfig()) == {}
    assert trainer_batching_kwargs(None) == {}
    assert trainer_batching_kwargs(BatchingConfig(mode="dynamic")) == {
        "use_distributed_sampler": False,
        "reload_dataloaders_every_n_epochs": 1,
    }
