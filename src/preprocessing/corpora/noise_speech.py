import os

import pandas as pd
import torch

from src.preprocessing.corpora._io import (
    load_audio,
    resample_to_16k,
    save_manifest_csv,
    save_wav_pcm16,
)

_DEMAND_FOLDERS: dict[int, str] = {
    1: "DKITCHEN",
    2: "DLIVING",
    3: "DWASHING",
    4: "NFIELD",
    5: "NPARK",
    6: "NRIVER",
    7: "OHALLWAY",
    8: "OMEETING",
    9: "OOFFICE",
    10: "PCAFETER",
    11: "PRESTO",
    12: "PSTATION",
    13: "SPSQUARE",
    14: "STRAFFIC",
    15: "SCAFE",
    16: "TBUS",
    17: "TCAR",
    18: "TMETRO",
}


def readSpeech_ATR(folderpath: str) -> pd.DataFrame:
    """Read ATR speech recordings and strip silence via Silero VAD."""
    vad_result = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=True,
        trust_repo=True,  # pyright: ignore[reportArgumentType]
    )
    assert isinstance(vad_result, tuple)
    vad_model, vad_utils = vad_result
    get_speech_timestamps, _, _, _, collect_chunks = vad_utils

    speech_atr = []
    for filename in os.listdir(folderpath):
        if filename.endswith(".wav") and filename.startswith("J_"):
            filepath = os.path.join(folderpath, filename)
            speech_raw, fs = load_audio(filepath)
            speech_raw = speech_raw.squeeze(0)
            speech_raw, fs = resample_to_16k(speech_raw, fs)
            speech_timestamps = get_speech_timestamps(
                speech_raw, vad_model, sampling_rate=fs
            )
            speech = collect_chunks(speech_timestamps, speech_raw)
            speech_atr.append(speech)

    return pd.DataFrame(zip(speech_atr, strict=False), columns=["ATR_speech"])


def readNoise_FSD18k(path: str, savepath: str) -> None:
    """Filter FSDnoisy18k noisy_small samples and export as 16 kHz PCM WAVs."""
    csv_path = os.path.join(path, "FSDnoisy18k.meta", "train.csv")
    df = pd.read_csv(csv_path)
    noise_filenames = set(df[df["noisy_small"] == 1]["fname"].tolist())
    audio_dir = os.path.join(path, "FSDnoisy18k.audio_train")
    for filename in os.listdir(audio_dir):
        if filename in noise_filenames:
            filepath = os.path.join(audio_dir, filename)
            noise_raw, fs = load_audio(filepath)
            noise_raw, fs = resample_to_16k(noise_raw, fs)
            save_wav_pcm16(
                os.path.join(savepath, f"FSD18k_{filename}"),
                noise_raw,
                sample_rate=fs,
            )


def checkfolder_DEMAND(No: int) -> str:
    """Return DEMAND environment folder name for index 1..18."""
    if No not in _DEMAND_FOLDERS:
        raise ValueError(f"Unknown DEMAND folder index: {No}")
    return _DEMAND_FOLDERS[No]


def readNoise_DEMAND(path: str, savepath: str, csv_savemode: str = "w") -> None:
    """Read noise recordings from DEMAND and export WAVs + noise_label.csv."""
    rows = []
    no = 0
    for suffix_no in range(1, 19):
        suffix = checkfolder_DEMAND(suffix_no)
        commonpath = os.path.join(path, suffix)
        for filename in sorted(os.listdir(commonpath)):
            if not filename.endswith(".wav"):
                continue
            no += 1
            filepath = os.path.join(commonpath, filename)
            noise_raw, fs = load_audio(filepath)
            noise_raw, fs = resample_to_16k(noise_raw, fs)

            out_name = f"DEMAND_No{no}.wav"
            save_wav_pcm16(
                os.path.join(savepath, "noise.data", out_name),
                noise_raw,
                sample_rate=fs,
            )
            stem = filename.split(".wav")[0]
            rows.append([out_name, f"{suffix}_{stem}"])

    noise_label = pd.DataFrame(rows, columns=["filename", "label"])
    save_manifest_csv(
        noise_label,
        os.path.join(savepath, "noise.metadata", "noise_label.csv"),
        csv_savemode=csv_savemode,
    )
