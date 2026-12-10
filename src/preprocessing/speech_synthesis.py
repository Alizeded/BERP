import os
import random

import numpy as np
import pandas as pd
import torch

from src.preprocessing.corpora._io import load_audio

shape = 6.1802
scale = 18.667


def speech_synthesis(
    num_occ: int,
    files: pd.DataFrame,
    max_seq_len: int,
    mask_dir: str = "./data/LibriSpeech/mask",
) -> tuple[torch.Tensor, torch.Tensor, list[list[str | int | float]]]:
    """Mix `num_occ` randomly selected speech utterances with gamma-sampled distances."""
    zeros_seq = torch.zeros(1, max_seq_len)
    mixed_speech = torch.zeros(1, max_seq_len)
    mixed_speech_label = torch.zeros(1, max_seq_len)
    start = max_seq_len
    tail = 0

    file_info: list[list[str | int | float]] = []
    for _ in range(num_occ):
        file_idx = random.randint(0, len(files) - 1)
        filepath = str(files.iloc[file_idx]["filename"])
        audio, _fs = load_audio(filepath)
        base_name = os.path.splitext(os.path.basename(filepath))[0]
        label_path = os.path.join(mask_dir, f"{base_name}.pt")
        label = torch.load(label_path, weights_only=True)
        start_idx = int(torch.randint(0, max_seq_len - audio.shape[-1], (1,)).item())
        start = min(start, start_idx)
        padded_audio = torch.cat(
            (
                zeros_seq[:, :start_idx],
                audio,
                zeros_seq[:, start_idx + audio.shape[-1] : max_seq_len],
            ),
            dim=-1,
        )
        assert padded_audio.shape[-1] == max_seq_len, "Padding error"

        padded_label = torch.cat(
            (
                zeros_seq[:, :start_idx],
                label,
                zeros_seq[:, start_idx + audio.shape[-1] : max_seq_len],
            ),
            dim=-1,
        )

        end_idx = start_idx + audio.shape[-1]
        tail = max(tail, end_idx)
        dist_speech = float(np.random.gamma(shape, scale)) / 100.0
        dist_tensor = torch.tensor(dist_speech).abs()
        if dist_tensor < 1:
            dist_tensor = dist_tensor + 1
        elif dist_tensor > 6:
            dist_tensor = torch.tensor(6.0)
        dist_attenuation = 1 / dist_tensor

        mixed_speech = mixed_speech + dist_attenuation * padded_audio
        mixed_speech_label = mixed_speech_label + padded_label

        file_info.append([base_name, start_idx, end_idx, float(dist_tensor)])

    shifted_info: list[list[str | int | float]] = [
        [base_name, int(start_idx) - start, int(end_idx) - start, dist_speech]
        for base_name, start_idx, end_idx, dist_speech in file_info
    ]
    mixed_speech = mixed_speech[:, start:tail]
    mixed_speech_label = mixed_speech_label[:, start:tail]

    return mixed_speech, mixed_speech_label, shifted_info


def mix_speech(
    num_occ: pd.Series,
    files: pd.DataFrame,
    mask_dir: str = "./data/LibriSpeech/mask",
) -> tuple[torch.Tensor, torch.Tensor, list[list[str | int | float]] | list[int]]:
    """Synthesize multi-speaker mixed speech and frame-level occupancy mask."""
    rir_volume = float(np.asarray(num_occ["rir_volume"]).item())
    occ_count = int(np.asarray(num_occ["num_occ"]).item())
    if occ_count != 0:
        if rir_volume < 400:
            max_seq_len = 10 * 16000
        elif rir_volume < 4000:
            max_seq_len = 20 * 16000
        else:
            max_seq_len = 25 * 16000
        filtered_files = files.loc[files["length"] < max_seq_len]
        assert isinstance(filtered_files, pd.DataFrame)
        mixed_speech, mixed_speech_label, file_info = speech_synthesis(
            occ_count, filtered_files, max_seq_len, mask_dir=mask_dir
        )
    else:
        mixed_speech = torch.zeros(1, 10 * 16000)
        mixed_speech_label = torch.zeros(1, 10 * 16000)
        file_info = [0, 0, 0, 0]

    mixed_speech_label = mixed_speech_label.to(dtype=torch.int8)

    return mixed_speech, mixed_speech_label, file_info
