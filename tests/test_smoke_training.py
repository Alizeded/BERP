from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import torch
from lightning import Trainer

from src.data.mixed_speech_datamodule import MixedSpeechDataModule
from src.data.reverb_datamodule import ReverbSpeechDataModule
from src.network.models.baselineCNNMLP import EnsembleCNNMLP
from src.network.models.baselineCRNN import CRNN
from src.network.models.numEstimator import NumOccEstimator
from src.network.models.room_parameter_estimator import RoomParameterEstimator
from src.network.multi_task_regressor import MultiTaskRegressorModule
from src.network.numEstimator_module import numEstimatorModule
from src.network.task_adapters import GaussianNLLAdapter, UtterancePointAdapter
from src.optimize.scheduler.tri_stage_lr_scheduler import TriStageLRScheduler


def _cpu_fast_trainer() -> Trainer:
    return Trainer(
        fast_dev_run=True,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
    )


def _run_full_lifecycle(
    module: Any,
    datamodule: Any,
) -> list[Any]:
    trainer = _cpu_fast_trainer()
    trainer.fit(model=module, datamodule=datamodule)
    trainer.validate(model=module, datamodule=datamodule)
    trainer.test(model=module, datamodule=datamodule)
    predictions = trainer.predict(model=module, datamodule=datamodule)
    assert predictions is not None and len(predictions) == 1
    return list(predictions)


def test_smoke_berp_e2e_and_linear_encoder(
    tmp_path: Path,
    reverb_corpus_factory: Callable[..., dict[str, Any]],
) -> None:
    """BERP parametric_predictor and linear-encoder models run fit/val/test/predict offline."""
    corpus = reverb_corpus_factory(
        tmp_path,
        num_syn_train=2,
        num_real_train=0,
        num_val=2,
        num_test=2,
        sample_lengths=(16000, 12800),
    )
    targets = ("sti", "tr", "volume", "dist_src")

    for decoder_type in ("parametric_predictor", "linear"):
        dm = ReverbSpeechDataModule(
            sources=corpus["sources_syn"],
            targets=targets,
            feat_type="mfcc",
            n_bins=32,
            batch_size=2,
            shuffle=False,
            num_workers=0,
        )
        net = RoomParameterEstimator(
            targets=targets,
            ch_in=32,
            ch_out=1,
            num_layers=1,
            num_heads=2,
            embed_dim=32,
            ch_scale=2,
            dropout_prob=0.0,
            feat_type="mfcc",
            decoder_type=decoder_type,
            num_layers_decoder=3,
            num_channels_decoder=16,
            kernel_size_decoder=3,
            dropout_decoder=0.0,
        )
        module = MultiTaskRegressorModule(
            net=net,
            optimizer=lambda params: torch.optim.Adam(params, lr=1e-3),
            targets=targets,
        )
        predictions = _run_full_lifecycle(module, dm)
        pred_batch = predictions[0]
        assert set(pred_batch.keys()) == set(targets)
        for target in targets:
            assert pred_batch[target].shape == (2,)


def test_smoke_baselines_cnnmlp_and_crnn(
    tmp_path: Path,
    reverb_corpus_factory: Callable[..., dict[str, Any]],
) -> None:
    """Baseline EnsembleCNNMLP and CRNN complete fit/val/test/predict on raw waveforms."""
    corpus = reverb_corpus_factory(
        tmp_path,
        num_syn_train=2,
        num_real_train=0,
        num_val=2,
        num_test=2,
        sample_lengths=(24000, 24000),
    )

    # EnsembleCNNMLP (GaussianNLLAdapter)
    cnnmlp_targets = ("tr", "volume")
    dm_cnnmlp = ReverbSpeechDataModule(
        sources=corpus["sources_syn"],
        targets=cnnmlp_targets,
        feat_type="waveform",
        norm_amplitude=False,
        normalization=False,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )
    cnnmlp_module = MultiTaskRegressorModule(
        net=EnsembleCNNMLP(
            n_fft_spectrogram=1024,
            hop_length_spectrogram=512,
            freq_bins=769,
            ch_out=4,
        ),
        optimizer=lambda params: torch.optim.Adam(params, lr=1e-3),
        targets=cnnmlp_targets,
        adapter=GaussianNLLAdapter(),
    )
    cnnmlp_preds = _run_full_lifecycle(cnnmlp_module, dm_cnnmlp)
    assert set(cnnmlp_preds[0].keys()) == set(cnnmlp_targets)

    # CRNN (UtterancePointAdapter)
    crnn_targets = ("sti", "tr", "c50", "c80")
    dm_crnn = ReverbSpeechDataModule(
        sources=corpus["sources_syn"],
        targets=crnn_targets,
        feat_type="waveform",
        norm_amplitude=False,
        normalization=False,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )
    crnn_module = MultiTaskRegressorModule(
        net=CRNN(
            ch_in=1,
            ch_out=4,
            n_mfcc=128,
            n_fft_mel=384,
            n_mels=128,
            hop_length_mel=192,
            dropout_prob=0.0,
            dist_src_est=False,
        ),
        optimizer=lambda params: torch.optim.Adam(params, lr=1e-3),
        targets=crnn_targets,
        adapter=UtterancePointAdapter(loss_type="mse"),
    )
    crnn_preds = _run_full_lifecycle(crnn_module, dm_crnn)
    assert set(crnn_preds[0].keys()) == set(crnn_targets)


def test_smoke_occupancy_num_estimator(
    tmp_path: Path,
    mixed_corpus_factory: Callable[..., Path],
) -> None:
    """numEstimatorModule + NumOccEstimator + MixedSpeechDataModule pass fast_dev_run."""
    data_dir = mixed_corpus_factory(
        tmp_path, num_samples=2, sample_lengths=(16000, 12800), num_classes=4
    )
    dm = MixedSpeechDataModule(
        raw_path="mixed_speech_uniform.data/reverb_mixed",
        test_path="mixed_speech.data/reverb_mixed",
        label_path="mixed_speech_label_uniform.data",
        label_test_path="mixed_speech_label.data",
        data_dir=str(data_dir),
        batch_size=2,
        shuffle=False,
        feat_type="mfcc",
        n_bins=32,
        hop_length=256,
        max_sample_len=16000,
        num_workers=0,
        pin_memory=False,
    )
    module = numEstimatorModule(
        net=NumOccEstimator(
            ch_in=32,
            ch_out=4,
            num_layers=1,
            num_heads=2,
            embed_dim=32,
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
    predictions = _run_full_lifecycle(module, dm)
    pred_batch = predictions[0]
    assert set(pred_batch.keys()) == {"pred_label", "groundtruth", "padding_mask"}
    assert len(pred_batch["pred_label"]) == 2
