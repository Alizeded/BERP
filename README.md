
<div align="center"> <h1>BERP: A Blind Estimator of Room Parameters for Single-Channel Noisy Speech Signals</h1> </div>

# The official implementation of BERP

[![pytorch](https://img.shields.io/badge/PyTorch_2.0+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![lightning](https://img.shields.io/badge/-Lightning_2.0+-792ee5?logo=pytorchlightning&logoColor=white)](https://pytorchlightning.ai/)
[![hydra](https://img.shields.io/badge/Config-Hydra_1.3-89b8cd)](https://hydra.cc/)
<a href="https://github.com/ashleve/lightning-hydra-template"><img alt="Template" src="https://img.shields.io/badge/-Lightning--Hydra--Template-017F2F?style=flat&logo=github&labelColor=gray"></a><br>
[![Paper](http://img.shields.io/badge/paper-arxiv.2405.04476-B31B1B.svg)](http://arxiv.org/abs/2405.04476)
<!-- [![Journal](http://img.shields.io/badge/Journal-2024-4b44ce.svg)](https://papers.nips.cc/paper/2020) -->

</div>

## Description

The implementation of Blind Estimator of Room Parameters (BERP) is Pytorch-based framework for predicting room acoustic and physical parameters all-in-one. The project is based on PyTorch Lightning and Hydra. This implementation includes the data preprocessing pipelines, model architectures, training and inference strategies, and experimental configurations.

## Installation

### Pre-requisites

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) (Python 3.12 or 3.13 is managed automatically by `uv`):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### uv installation

```bash
# clone project
git clone https://github.com/Alizeded/BERP
cd BERP

# install dependencies with CUDA 13.4 (also supports cu132, cu128, cu126, and cpu)
uv sync --extra cu134 --extra toolbox --extra logging --extra integration

# or install with CUDA 13.2 or CUDA 12.6
uv sync --extra cu132 --extra toolbox --extra logging --extra integration
uv sync --extra cu126 --extra toolbox --extra logging --extra integration

# or CPU-only
uv sync --extra cpu --extra toolbox --extra logging --extra integration

# install development, linting, and type-checking tools (ruff, pytest, basedpyright)
uv sync --extra cu134 --group dev
```

### Linting, type checking, and tests

```bash
uv run --only-group lint ruff check .
uv run --only-group lint ruff format --check .
uv run basedpyright
uv run pytest
```

## Data download and preprocessing

The data is also avaliable, you can download from the cloud storage

```bash
https://jstorage.app.box.com/v/berp-datasets
```

Then, unzip the data and put it in the `data` directory.

`notebooks/dataset_preprocess.ipynb`, `notebooks/mix_real_record_preprocess.py`, and the unified CLI `scripts/synthesize.py` (`rir-speech`, `sim-rir-speech`, `mixed-speech`) implement the offline data preprocessing and synthesis pipeline.

## How to run

Train models with the unified `src/train.py` entrypoint and Hydra overrides for `model` and `data`:

```bash
# Train the default unified BERP end-to-end model on mixed synthetic + real speech (single GPU)
uv run python src/train.py trainer=gpu

# Train BERP for a single target parameter (e.g. tr, sti, volume, dist_src)
uv run python src/train.py model=berp_single +single_target=tr trainer=gpu

# Train BERP linear-encoder ablation or hybrid SSIR model
uv run python src/train.py model=berp_linear_encoder trainer=gpu
uv run python src/train.py model=berp_hybrid data=reverb_hybrid_mixreal trainer=gpu

# Train baseline models (e.g. CRNN, CNNMLP, FullCNN, REnet, TAECNN)
uv run python src/train.py model=baseline_crnn data=reverb_baseline_mixreal trainer=gpu

# Train the occupancy estimator
uv run python src/train.py experiment=occupancy trainer=gpu
```

```bash
# Multi-GPU DDP training (2 GPUs)
uv run python src/train.py trainer=ddp
uv run python src/train.py experiment=occupancy trainer=ddp
```

## Configuration of training

Refer to `configs/model/`, `configs/data/`, `configs/callbacks/default.yaml`, `configs/logger/wandb.yaml`, and `configs/train.yaml` for all available presets and overrides.

### Length-aware batching and packed sequences

Fixed padded batches remain the default. To group audio by length and limit the number of frames per training batch, run:

```bash
uv run python src/train.py trainer=gpu data.batching.mode=dynamic \
    data.batching.max_tokens=12000 data.batching.max_sentences=48 \
    data.batching.bucket_size=512
```

To also use packed sequences in the BERP Conformer and occupancy estimator:

```bash
uv run python src/train.py trainer=gpu data.batching.mode=dynamic \
    data.batching.max_tokens=12000 data.batching.max_sentences=48 \
    data.collation=packed
```

- `max_tokens` counts input frames per device for spectral features, or samples per device for raw waveforms. It must be at least as large as the longest clipped example. With `token_count_method=auto`, padded batches count `B * max(T)` and packed batches count `sum(T)`. Use `max_length` for a conservative packed budget when convolution memory dominates.
- `max_sentences` caps the number of examples. If unset, it defaults to `data.batch_size`. Set `bucket_size=0` to disable length bucketing. With weighted sampling, lengths are sorted inside consecutive weighted draw windows rather than globally, preserving the weighted order between windows.
- `BatchLayout` tracks the lengths and offsets for both representations. Packed XPOS attention uses block-diagonal xFormers attention when supported, or per-utterance PyTorch SDPA otherwise. The waveform prenet and temporal convolutions use separate padded rows. Batch normalization ignores padded frames. Existing checkpoint parameters still load, but outputs can differ near sequence boundaries because padding no longer affects convolution or normalization.
- Dynamic batching changes training only. Validation, test, and prediction retain their fixed batch size and ordering. Packed collation can also be used for these stages. Baseline CNN and RNN models still compute on padded tensors, so prefer padded collation for baselines.
- The training entrypoint disables Lightning's automatic distributed sampler and reloads dynamic loaders each epoch. Custom `Trainer` callers must set `use_distributed_sampler=False` and `reload_dataloaders_every_n_epochs=1`. Use a DDP strategy with unused-parameter detection for the existing encoder; the `trainer=ddp` preset uses FSDP. A shared seed produces the same epoch plan on all ranks. If the last group has fewer examples than ranks, the sampler repeats examples unless `data.batching.drop_last=true`.
- Epoch plans are reproducible on resume with the same data, world size, and seed. Exact mid-epoch data cursor restoration is not supported. For the occupancy estimator, set `+model.optim_cfg.max_steps` if you need an exact step-based schedule rather than Lightning's estimate for variable-length epochs.

#### Lightning integration

Training-specific batch planning, Trainer options, and distributed loss normalization live in `src/training/`. Shared collation and `BatchLayout` remain in `src/data/`.

The data modules use Lightning's existing hooks rather than a custom training loop:

1. `setup(stage)` creates the requested datasets. Length metadata is read lazily when dynamic training needs it.
2. `train_dataloader()` reads `trainer.current_epoch`, `global_rank`, and `world_size`. It returns a DataLoader with an epoch-specific `DynamicBatchSampler`. The sampler builds the global batch plan before Lightning queries the loader length.
3. Lightning reloads the dynamic loader every epoch. Its own sampler-epoch handling calls `set_epoch(epoch)` on the nested `LengthBucketSampler`. A custom `on_train_epoch_start` callback would run after the loader length was calculated, which is too late to change the number of batches.
4. `training_step()` computes the task loss with frame or utterance counts for distributed normalization. Lightning owns backpropagation, optimizer updates, and checkpointing.
5. `val_dataloader()`, `test_dataloader()`, and `predict_dataloader()` keep fixed batches and shard samples when the dynamic training adapter owns distributed sampling.

## Evaluation and inference

```bash
# Evaluate a trained checkpoint on the configured test split
uv run python src/eval.py ckpt_path=/path/to/checkpoint.ckpt
uv run python src/eval.py model=berp_e2e data=reverb_e2e_real ckpt_path=/path/to/checkpoint.ckpt
uv run python src/eval.py model=num_estimator data=mixed_speech ckpt_path=/path/to/checkpoint.ckpt

# Run inference and save predictions (default: ${paths.output_dir}/predictions.pt)
uv run python src/inference.py ckpt_path=/path/to/checkpoint.ckpt
uv run python src/inference.py model=num_estimator data=mixed_speech ckpt_path=/path/to/checkpoint.ckpt pred_path=predictions_num_occ.pt
```

More details about evaluation and inference options can be found in `configs/eval.yaml` and `configs/inference.yaml`.

## Pretrained weights

Pretrained weights are hosted publicly on Hugging Face: **[`alz00/BERP`](https://huggingface.co/alz00/BERP)** (clean weights-only PyTorch Lightning `.ckpt` files with canonical `state_dict` keys, `weights_only=True` compatible, and integrity checksums in `SHA256SUMS.txt`).

| File | Module | Featurizer | Epoch | Hydra Preset |
|---|---|---|---:|---|
| `unified/berp_unified_mfcc.ckpt` | Unified (10 params) | `mfcc` | 249 | `model=berp_e2e data=reverb_e2e_mixreal model.net.feat_type=mfcc data.feat_type=mfcc` |
| `unified/berp_unified_mel.ckpt` | Unified (10 params) | `mel` | 259 | `model=berp_e2e data=reverb_e2e_mixreal model.net.feat_type=mel data.feat_type=mel` |
| `unified/berp_unified_gammatone.ckpt` | Unified (10 params) | `gammatone` | 259 | `model=berp_e2e data=reverb_e2e_mixreal model.net.feat_type=gammatone data.feat_type=gammatone` |
| `unified/berp_unified_spectrogram.ckpt` | Unified (10 params) | `spectrogram` | 279 | `model=berp_e2e data=reverb_e2e_mixreal model.net.feat_type=spectrogram data.feat_type=spectrogram` |
| `occupancy/berp_occupancy_mfcc.ckpt` | Occupancy (18 classes) | `mfcc` | 39 | `model=num_estimator data=mixed_speech model.net.feat_type=mfcc data.feat_type=mfcc` |
| `occupancy/berp_occupancy_mel.ckpt` | Occupancy (18 classes) | `mel` | 29 | `model=num_estimator data=mixed_speech model.net.feat_type=mel data.feat_type=mel` |
| `occupancy/berp_occupancy_gammatone.ckpt` | Occupancy (18 classes) | `gammatone` | 49 | `model=num_estimator data=mixed_speech model.net.feat_type=gammatone data.feat_type=gammatone` |
| `occupancy/berp_occupancy_spectrogram.ckpt` | Occupancy (18 classes) | `spectrogram` | 29 | `model=num_estimator data=mixed_speech model.net.feat_type=spectrogram data.feat_type=spectrogram` |

```bash
# Download all checkpoints via Hugging Face CLI
hf download alz00/BERP --local-dir checkpoints/

# Or download a single checkpoint
hf download alz00/BERP unified/berp_unified_mfcc.ckpt --local-dir checkpoints/

# Evaluate the downloaded checkpoint
uv run python src/eval.py model=berp_e2e data=reverb_e2e_mixreal \
    model.net.feat_type=mfcc data.feat_type=mfcc \
    ckpt_path=checkpoints/unified/berp_unified_mfcc.ckpt
```

```python
from huggingface_hub import hf_hub_download

ckpt_path = hf_hub_download(
    repo_id="alz00/BERP",
    filename="unified/berp_unified_mfcc.ckpt",
)
```

## License

BERP is licensed under the [GNU Affero General Public License, version 3 or later](LICENSE) (`AGPL-3.0-or-later`).

Third-party code retains its original licenses. See [Third-party notices](THIRD_PARTY_NOTICES.txt).

## Acknowledgments

This project obtained the great favours from Jianan Chen, our good friend. Thanks for his great help.

## Citation

If you find this repository useful in your research, or if you want to refer to the methodology and code, please cite the following paper:

```bibtex
@misc{wang2024berp,
      title={BERP: A Blind Estimator of Room Parameters for Single-Channel Noisy Speech Signals}, 
      author={Lijun Wang and Yixian Lu and Ziyan Gao and Kai Li and Jianqiang Huang and Yuntao Kong and Shogo Okada},
      year={2025},
      eprint={2405.04476},
      archivePrefix={arXiv},
      primaryClass={eess.AS}
}
```
