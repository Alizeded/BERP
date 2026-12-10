import ast
import os
import random
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as f
import torchaudio.functional as F
from tqdm import tqdm

from src.preprocessing.corpora._io import load_audio, save_wav_pcm16
from src.preprocessing.speech_synthesis import mix_speech
from src.utils.AcousticParameterUtils import RIRestThTt


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _resolve_workers(workers: int | None, reserve_cpus: int = 12) -> int:
    if workers is not None:
        return max(1, workers)
    cpu_count = os.cpu_count() or 1
    return max(1, cpu_count - reserve_cpus)


def _load_noise_database(
    noise_manifest_path: str, noise_data_dir: str, seed: int
) -> list[torch.Tensor]:
    noise_label = pd.read_csv(noise_manifest_path)
    noise_database = []
    for filename in noise_label["filename"]:
        noise, _fs = load_audio(os.path.join(noise_data_dir, str(filename)))
        noise_database.append(noise)
    random.Random(seed).shuffle(noise_database)
    return noise_database


def _sample_noise_and_snr(
    target_len: int,
    leading_shape: torch.Size,
    noise_database: list[torch.Tensor],
    snr_levels: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    noise_idx = int(torch.randint(len(noise_database), (1,)).item())
    noise_pad = f.interpolate(
        noise_database[noise_idx].unsqueeze(0), size=target_len
    ).squeeze(0)
    snr_tensor = torch.tensor(list(snr_levels))
    snr_idx = int(torch.randint(snr_tensor.numel(), (1,)).item())
    snr_val = snr_tensor[snr_idx].reshape(1)
    if leading_shape:
        snr_val = snr_val.expand(leading_shape)
    return noise_pad, snr_val


def _add_random_noise(
    speech: torch.Tensor,
    noise_database: list[torch.Tensor],
    snr_levels: Sequence[int],
) -> tuple[torch.Tensor, float]:
    noise_pad, snr_val = _sample_noise_and_snr(
        speech.size(-1), speech.shape[:-1], noise_database, snr_levels
    )
    return F.add_noise(speech, noise_pad, snr=snr_val), float(
        snr_val.reshape(-1)[0].item()
    )


def calculate_angles_arctan(
    src_pos: Sequence[float], mic_pos: Sequence[float]
) -> tuple[float, float]:
    """Calculate normalized azimuth and elevation angles (divided by pi) using arctan."""
    src = np.array(src_pos)
    mic = np.array(mic_pos)
    vector = mic - src
    horizontal_dist = float(np.sqrt(vector[0] ** 2 + vector[1] ** 2))

    if vector[0] != 0:
        azimuth = float(np.arctan(vector[1] / vector[0]))
    elif vector[1] > 0:
        azimuth = float(np.pi / 2)
    elif vector[1] < 0:
        azimuth = float(3 * np.pi / 2)
    else:
        azimuth = 0.0

    if horizontal_dist != 0:
        elevation = float(np.arctan(vector[2] / horizontal_dist))
    else:
        elevation = float(np.pi / 2 if vector[2] > 0 else -np.pi / 2)

    return azimuth / float(np.pi), elevation / float(np.pi)


def _synth_recorded_item(
    rir_row: pd.Series,
    speech_row: pd.Series,
    rir_data_dir: str,
    noise_database: list[torch.Tensor],
    snr_levels: Sequence[int],
) -> tuple[object, ...]:
    rir_path = os.path.join(rir_data_dir, str(rir_row["RIR"]))
    rir, _fs = load_audio(rir_path)
    speech, _fs = load_audio(str(speech_row["filename"]))

    reverb_speech = F.fftconvolve(speech, rir)
    noise_reverb_speech, snr_db = _add_random_noise(
        reverb_speech, noise_database, snr_levels
    )

    volume_vec = ast.literal_eval(str(rir_row["volume"]))
    volume = torch.tensor(volume_vec).prod().round(decimals=0)
    volume_log10 = round(float(volume.log10().item()), 3)

    return (
        noise_reverb_speech,
        reverb_speech,
        rir_row["Th_norm"],
        rir_row["Tt_norm"],
        rir_row["volume_log10_norm"],
        rir_row["Th"],
        rir_row["Tt"],
        volume.tolist(),
        volume_log10,
        rir_row["distRcv"],
        rir_row["oriSrc"],
        snr_db,
    )


def synthesize_recorded_rir_speech(
    speech_manifest_path: str = "./data/LibriSpeech/audio_long_manifest.csv",
    rir_manifest_path: str = "./data/RIR_aggregated/RIR.metadata/RIRLabelAugmentV2.csv",
    rir_data_dir: str = "./data/RIR_aggregated/RIR.data",
    noise_manifest_path: str = "./data/noise_dataset/noise.metadata/noise_label.csv",
    noise_data_dir: str = "./data/noise_dataset/noise.data",
    output_dir: str = "./data/noiseReverbSpeech",
    snr_levels: Sequence[int] = (0, 5, 10, 15, 20, 100),
    workers: int | None = None,
    seed: int = 2036,
) -> pd.DataFrame:
    """Convolve recorded RIRs with speech utterances and add background noise across SNRs."""
    _seed_all(seed)
    speech_manifest = pd.read_csv(speech_manifest_path)
    rir_manifest = pd.read_csv(rir_manifest_path)
    speech_sampled = speech_manifest.sample(
        n=len(rir_manifest),
        replace=len(speech_manifest) < len(rir_manifest),
        random_state=seed,
    )
    noise_database = _load_noise_database(noise_manifest_path, noise_data_dir, seed)

    save_path = os.path.join(output_dir, "speech.data")
    save_path_clean = os.path.join(output_dir, "speech_clean.data")
    os.makedirs(save_path, exist_ok=True)
    os.makedirs(save_path_clean, exist_ok=True)

    resolved_workers = _resolve_workers(workers, reserve_cpus=12)
    rows = []
    if resolved_workers == 1:
        results_iter = [
            _synth_recorded_item(
                rir_manifest.iloc[i],
                speech_sampled.iloc[i],
                rir_data_dir,
                noise_database,
                snr_levels,
            )
            for i in tqdm(range(len(rir_manifest)))
        ]
    else:
        with ThreadPoolExecutor(max_workers=resolved_workers) as executor:
            futures = [
                executor.submit(
                    _synth_recorded_item,
                    rir_manifest.iloc[i],
                    speech_sampled.iloc[i],
                    rir_data_dir,
                    noise_database,
                    snr_levels,
                )
                for i in range(len(rir_manifest))
            ]
            results_iter = [t.result() for t in tqdm(futures)]

    for j, res in enumerate(results_iter):
        noise_reverb_speech = res[0]
        reverb_speech = res[1]
        assert isinstance(noise_reverb_speech, torch.Tensor)
        assert isinstance(reverb_speech, torch.Tensor)

        noisy_name = f"reverbSpeech_No{j}.wav"
        clean_name = f"clean_No{j}.wav"
        save_wav_pcm16(os.path.join(save_path, noisy_name), noise_reverb_speech)
        save_wav_pcm16(os.path.join(save_path_clean, clean_name), reverb_speech)

        rows.append(
            [
                noisy_name,
                clean_name,
                res[2],
                res[3],
                res[4],
                res[5],
                res[6],
                res[7],
                res[8],
                res[9],
                res[10],
                res[11],
            ]
        )

    metadata = pd.DataFrame(
        rows,
        columns=[
            "reverbSpeech",
            "cleanSpeech",
            "Th_unitary",
            "Tt_unitary",
            "volume_log10_unitary",
            "Th",
            "Tt",
            "volume",
            "volume_log10",
            "distRcv",
            "oriSrc",
            "snr_dB",
        ],
    )
    metadata.to_csv(os.path.join(output_dir, "reverbSpeech.metadata.csv"), index=False)
    return metadata


def synthesize_simulated_rir_speech(
    split: Literal["train", "val"] = "train",
    speech_manifest_path: str = "./data/LibriSpeech/audio_long_manifest_local.csv",
    sim_rir_manifest_path: str | None = None,
    noise_manifest_path: str = "./data/noise_dataset/noise.metadata/noise_label.csv",
    noise_data_dir: str = "./data/noise_dataset/noise.data",
    output_dir: str = "./data/noiseReverbSpeech",
    snr_levels: Sequence[int] = (0, 5, 10, 15, 20, 100),
    start_index: int | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """Simulate ShoeBox RIRs with pyroomacoustics, convolve speech, and add noise."""
    import pyroomacoustics as pra  # pyright: ignore[reportMissingImports]

    if split not in ("train", "val"):
        raise ValueError(f"Unsupported split: {split!r}")

    resolved_seed = seed if seed is not None else (2036 if split == "train" else 3046)
    resolved_start = (
        start_index if start_index is not None else (0 if split == "train" else 43430)
    )
    resolved_sim_manifest = sim_rir_manifest_path or os.path.join(
        output_dir, f"{split}_manifest_RIR_sim.csv"
    )

    _seed_all(resolved_seed)
    speech_manifest = pd.read_csv(speech_manifest_path)
    sim_rir_manifest = pd.read_csv(resolved_sim_manifest)
    speech_sampled = speech_manifest.sample(
        n=len(sim_rir_manifest),
        replace=len(speech_manifest) < len(sim_rir_manifest),
        random_state=resolved_seed,
    )
    noise_database = _load_noise_database(
        noise_manifest_path, noise_data_dir, resolved_seed
    )

    save_path = os.path.join(output_dir, "sim_speech.data")
    os.makedirs(save_path, exist_ok=True)

    fs = 16000
    rows = []
    for offset in tqdm(range(len(sim_rir_manifest))):
        rir_row = sim_rir_manifest.iloc[offset]
        speech_row = speech_sampled.iloc[offset]

        rt60_tgt = float(rir_row["T60"])
        room_dim = ast.literal_eval(str(rir_row["volume_dim"]))
        src_pos = ast.literal_eval(str(rir_row["srcPos"]))
        mic_pos = ast.literal_eval(str(rir_row["micPos"]))

        e_absorption, max_order = pra.inverse_sabine(rt60_tgt, room_dim)
        room = pra.ShoeBox(
            room_dim, fs=fs, materials=pra.Material(e_absorption), max_order=max_order
        )
        room.add_source(src_pos)
        room.add_microphone(mic_pos)
        room.compute_rir()

        rir = torch.tensor(room.rir[0][0])
        est_result = RIRestThTt(rir, fs)
        th_tensor, tt_tensor = est_result[0], est_result[1]
        assert isinstance(tt_tensor, torch.Tensor)
        th = round(float(th_tensor.item()), 3)
        tt = round(float(tt_tensor.item()), 3)

        speech, _ = load_audio(str(speech_row["filename"]))
        reverb_speech = F.fftconvolve(speech, rir.unsqueeze(0))
        noise_reverb_speech, snr_db = _add_random_noise(
            reverb_speech, noise_database, snr_levels
        )

        volume = rir_row["volume"]
        volume_log10 = round(float(np.log10(float(volume))), 3)
        azimuth, elevation = calculate_angles_arctan(src_pos, mic_pos)

        sample_idx = resolved_start + offset
        wav_name = f"reverbSpeech_No{sample_idx}.wav"
        save_wav_pcm16(
            os.path.join(save_path, wav_name), noise_reverb_speech, sample_rate=fs
        )

        rows.append(
            [
                wav_name,
                rir_row["volume_log10_norm"],
                th,
                tt,
                volume.tolist() if hasattr(volume, "tolist") else float(volume),
                volume_log10,
                rir_row["distRcv"],
                rir_row["distRcv_norm"],
                azimuth,
                elevation,
                snr_db,
            ]
        )

    metadata = pd.DataFrame(
        rows,
        columns=[
            "reverbSpeech",
            "volume_log10_unitary",
            "Th",
            "Tt",
            "volume",
            "volume_log10",
            "distRcv",
            "distRcv_norm",
            "azimuth",
            "elevation",
            "snr_dB",
        ],
    )
    metadata = metadata.sample(frac=1, random_state=resolved_seed)
    metadata.to_csv(os.path.join(output_dir, f"{split}_sim_manifest.csv"), index=False)
    return metadata


@dataclass(frozen=True)
class _MixedSpeechJobConfig:
    rir_data_dir: str
    mask_dir: str
    early_cutoff_sec: float
    with_noise: bool
    snr_levels: tuple[int, ...]
    audio_save_dir: str
    meta_save_dir: str
    label_save_dir: str


def _process_mixed_speech_item(
    idx: int,
    rir_row: pd.Series,
    speech_manifest: pd.DataFrame,
    num_occ_row: pd.Series,
    noise_database: list[torch.Tensor] | None,
    cfg: _MixedSpeechJobConfig,
) -> tuple[list[object], list[object]]:
    rir_path = os.path.join(cfg.rir_data_dir, str(rir_row["RIR"]))
    rir, fs = load_audio(rir_path)
    mixed_sp, mixed_speech_label, file_info = mix_speech(
        num_occ_row, speech_manifest, mask_dir=cfg.mask_dir
    )

    rir = rir / rir.max(dim=-1)[0]
    rir = rir[:, int(cfg.early_cutoff_sec * fs) :]
    reverb_mixed_speech = F.fftconvolve(mixed_sp, rir, mode="full")
    reverb_mixed_speech = reverb_mixed_speech[:, : mixed_sp.numel()]

    if cfg.with_noise:
        assert noise_database is not None and len(noise_database) > 0
        noise_pad, snr_val = _sample_noise_and_snr(
            reverb_mixed_speech.size(-1),
            reverb_mixed_speech.shape[:-1],
            noise_database,
            cfg.snr_levels,
        )
        reverb_mixed_speech = F.add_noise(reverb_mixed_speech, noise_pad, snr=snr_val)
        mixed_sp = F.add_noise(mixed_sp, noise_pad, snr=snr_val)

    info_path = os.path.join(cfg.meta_save_dir, f"reverb_mixed_speech_No{idx}_info.txt")
    with open(info_path, "w") as f_info:
        if file_info and isinstance(file_info[0], list):
            for entry in file_info:
                assert isinstance(entry, list)
                base_name, start_idx, end_idx, dist_speech = entry
                print(
                    ",".join(
                        [str(base_name), str(start_idx), str(end_idx), str(dist_speech)]
                    ),
                    file=f_info,
                )

    wav_name = f"mixed_speech_No{idx}.wav"
    label_name = f"mixed_speech_No{idx}.pt"
    save_wav_pcm16(
        os.path.join(cfg.audio_save_dir, "reverb_mixed", wav_name),
        reverb_mixed_speech,
    )
    save_wav_pcm16(
        os.path.join(cfg.audio_save_dir, "clean_mixed", wav_name),
        mixed_sp,
    )
    torch.save(mixed_speech_label, os.path.join(cfg.label_save_dir, label_name))

    rir_info = rir_row["RIR"]
    occ_val = num_occ_row["num_occ"]
    return [wav_name, label_name, occ_val, rir_info], [wav_name, label_name, occ_val]


def synthesize_mixed_occupancy_speech(
    with_noise: bool = False,
    distribution: Literal["gmm", "uniform"] = "gmm",
    rir_manifest_path: str = "./data/RIR_aggregated/RIR.metadata/RIRLabelAugmentV2.csv",
    rir_data_dir: str = "./data/RIR_aggregated/RIR.data",
    speech_manifest_path: str = "./data/LibriSpeech/LibriSpeech_label.csv",
    occupancy_manifest_path: str | None = None,
    mask_dir: str = "./data/LibriSpeech/mask",
    noise_manifest_path: str = "./data/noise_dataset/noise.metadata/noise_label.csv",
    noise_data_dir: str = "./data/noise_dataset/noise.data",
    output_dir: str | None = None,
    early_cutoff_sec: float | None = None,
    snr_levels: Sequence[int] = (25, 30, 35, 40, 45, 50, 100),
    workers: int | None = None,
    seed: int = 2036,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthesize multi-speaker occupancy mixtures with optional noise and occupancy distribution."""
    if distribution not in ("gmm", "uniform"):
        raise ValueError(f"Unsupported distribution: {distribution!r}")

    _seed_all(seed)
    resolved_output_dir = output_dir or (
        "./data/mixed_speech_noise" if with_noise else "./data/mixed_speech"
    )
    if occupancy_manifest_path is not None:
        resolved_occ_path = occupancy_manifest_path
    elif distribution == "uniform":
        resolved_occ_path = "./data/RIR_aggregated/RIR.metadata/num_occu_uniform.csv"
    elif with_noise:
        resolved_occ_path = "./data/RIR_aggregated/RIR.metadata/num_occu.csv"
    else:
        resolved_occ_path = "./data/RIR_aggregated/RIR.metadata/num_occ.csv"

    if early_cutoff_sec is not None:
        resolved_cutoff = early_cutoff_sec
    elif not with_noise:
        resolved_cutoff = 0.00417
    elif distribution == "gmm":
        resolved_cutoff = 0.08
    else:
        resolved_cutoff = 0.05

    rir_manifest = pd.read_csv(rir_manifest_path)
    speech_manifest = pd.read_csv(speech_manifest_path)
    num_occ_df = pd.read_csv(resolved_occ_path)

    noise_database = (
        _load_noise_database(noise_manifest_path, noise_data_dir, seed)
        if with_noise
        else None
    )

    suffix = "_uniform" if distribution == "uniform" else ""
    audio_save_dir = os.path.join(resolved_output_dir, f"mixed_speech{suffix}.data")
    meta_save_dir = os.path.join(resolved_output_dir, f"mixed_speech{suffix}.metadata")
    label_save_dir = os.path.join(
        resolved_output_dir, f"mixed_speech_label{suffix}.data"
    )
    os.makedirs(os.path.join(audio_save_dir, "reverb_mixed"), exist_ok=True)
    os.makedirs(os.path.join(audio_save_dir, "clean_mixed"), exist_ok=True)
    os.makedirs(meta_save_dir, exist_ok=True)
    os.makedirs(label_save_dir, exist_ok=True)

    cfg = _MixedSpeechJobConfig(
        rir_data_dir=rir_data_dir,
        mask_dir=mask_dir,
        early_cutoff_sec=resolved_cutoff,
        with_noise=with_noise,
        snr_levels=tuple(snr_levels),
        audio_save_dir=audio_save_dir,
        meta_save_dir=meta_save_dir,
        label_save_dir=label_save_dir,
    )

    resolved_workers = _resolve_workers(
        workers, reserve_cpus=24 if not with_noise else 16
    )
    total = len(rir_manifest)

    reverb_rows = []
    clean_rows = []
    if resolved_workers == 1:
        for i in tqdm(range(total)):
            rev_row, cln_row = _process_mixed_speech_item(
                i,
                rir_manifest.iloc[i],
                speech_manifest,
                num_occ_df.iloc[i],
                noise_database,
                cfg,
            )
            reverb_rows.append(rev_row)
            clean_rows.append(cln_row)
    else:
        with ThreadPoolExecutor(max_workers=resolved_workers) as executor:
            futures = [
                executor.submit(
                    _process_mixed_speech_item,
                    i,
                    rir_manifest.iloc[i],
                    speech_manifest,
                    num_occ_df.iloc[i],
                    noise_database,
                    cfg,
                )
                for i in range(total)
            ]
            for fut in tqdm(futures):
                rev_row, cln_row = fut.result()
                reverb_rows.append(rev_row)
                clean_rows.append(cln_row)

    reverb_df = pd.DataFrame(
        reverb_rows,
        columns=["mixed_speech", "mixed_speech_label", "numOcc", "rir_info"],
    )
    clean_df = pd.DataFrame(
        clean_rows,
        columns=["mixed_speech", "mixed_speech_label", "numOcc"],
    )

    reverb_df.to_csv(
        os.path.join(resolved_output_dir, f"reverb_mixed_speech_manifest{suffix}.csv"),
        index=False,
    )
    clean_df.to_csv(
        os.path.join(resolved_output_dir, f"mixed_speech_manifest{suffix}.csv"),
        index=False,
    )
    return reverb_df, clean_df
