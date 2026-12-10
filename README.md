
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

## Weights are also available, you can download the weights from the following link:

```bash
# you can copy & paste the following cloud storage link to your browser
# unified module with four types of featurizers
https://jstorage.box.com/s/3164ikshkfml1apsb1diva4h3s7bhmww

# occupancy module with four types of featurizers
https://jstorage.box.com/s/x6ac1z6n982jftb6jsnrqqazxn3iscx
```

After obtaining the weights, please check the `eval.yaml` or `inference.yaml` in the `configs` directory to put the weights in the correct path for the evaluation or inference.

PS2: We have checked the validity of the download link, there should be no problem with the download link. We are working on migrating the dataset to the hugginggface dataset hub. Please stay tuned.

## License

This project is licensed under the GPL-3.0 License - see the [LICENSE](LICENSE) file for details.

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
