import os
import random
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import sklearn.model_selection as skms
import torch

from src.preprocessing.corpora._io import (
    load_audio,
    resample_to_16k,
    save_manifest_csv,
    save_wav_pcm16,
)
from src.utils.AcousticParameterUtils import (
    CenterTime,
    Clarity,
    Definition,
    EarlyDecayTime,
    PercentageArticulationLoss,
    RapidSpeechTransmissionIndex,
    RIRestThTt,
)

_BUT_ROOMS: dict[int, tuple[str, str]] = {
    1: ("Hotel_SkalskyDvur_ConferenceRoom2", "rmID_3"),
    2: ("Hotel_SkalskyDvur_Room112", "rmID_4"),
    3: ("VUT_FIT_C236", "rmID_5"),
    4: ("VUT_FIT_D105", "rmID_6"),
    5: ("VUT_FIT_E112", "rmID_7"),
    6: ("VUT_FIT_L207", "rmID_8"),
    7: ("VUT_FIT_L212", "rmID_9"),
    8: ("VUT_FIT_L227", "rmID_10"),
    9: ("VUT_FIT_Q301", "rmID_11"),
}

_BUT_RETRANS_FOLDERS = [4, 6, 7, 8, 9]


def checkfolder_BUT(folderNo: int) -> str:
    """Return relative folder suffix for a BUT room index."""
    if folderNo not in _BUT_ROOMS:
        raise ValueError(f"Unknown BUT folder index: {folderNo}")
    return f"/{_BUT_ROOMS[folderNo][0]}/MicID01"


def volume_BUT(folderNo: int, commonpath: str) -> torch.Tensor:
    """Read room dimensions [depth, width, height] from BUT env_meta.txt."""
    if folderNo not in _BUT_ROOMS:
        raise ValueError(f"Unknown BUT folder index: {folderNo}")
    env_path = os.path.join(commonpath, _BUT_ROOMS[folderNo][0], "env_meta.txt")
    csv_env = pd.read_csv(env_path, sep="\t", header=None)
    dims = []
    for key in ("$EnvDepth", "$EnvWidth", "$EnvHeight"):
        val = float(csv_env.loc[csv_env[0] == key, 1].iloc[0])
        dims.append(torch.tensor(val).round(decimals=1).reshape(1))
    return torch.cat(dims)


def room_ID_BUT(folderNo: int) -> str:
    """Return canonical room ID for a BUT room index."""
    if folderNo not in _BUT_ROOMS:
        raise ValueError(f"Unknown BUT folder index: {folderNo}")
    return _BUT_ROOMS[folderNo][1]


def _read_but_mic_metadata(
    mic_meta_path: str, mic_idx: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Parse distance, azimuth, and elevation from BUT mic_meta.txt."""
    rir_metadata = pd.read_csv(mic_meta_path, sep="\t", header=None)
    prefix = f"$EnvMic{mic_idx}Rel"
    dist_val = float(
        rir_metadata.loc[rir_metadata[0] == f"{prefix}Distance", 1].iloc[0]
    )
    az_val = float(rir_metadata.loc[rir_metadata[0] == f"{prefix}Azimuth", 1].iloc[0])
    el_val = float(rir_metadata.loc[rir_metadata[0] == f"{prefix}Elevation", 1].iloc[0])

    dist_rcv = torch.tensor(dist_val).round(decimals=3)
    azimuth = torch.deg2rad(torch.tensor(az_val)) / torch.pi
    elevation = torch.deg2rad(torch.tensor(el_val)) / torch.pi
    return dist_rcv, azimuth, elevation


def _load_but_rir_16k(rir_dir: str, only_v00: bool = False) -> tuple[torch.Tensor, int]:
    """Load and resample a BUT RIR file to 16 kHz 1D tensor."""
    candidates = os.listdir(rir_dir)
    if only_v00:
        candidates = [file for file in candidates if file.endswith("v00.wav")]
    rir, fs = load_audio(os.path.join(rir_dir, candidates[0]))
    rir = rir.reshape(-1)
    return resample_to_16k(rir, fs)


def readRIR_BUT(commonpath: str, savepath: str, csv_savemode: str = "w") -> None:
    """Read RIRs from the BUT ReverbDB and export WAVs + metadata CSV."""
    j = 0
    rows = []
    for folder_no in range(1, 10):
        path = os.path.join(commonpath, checkfolder_BUT(folder_no).lstrip("/"))
        for foldername in sorted(os.listdir(path)):
            if not foldername.startswith("SpkID"):
                continue
            for i in range(1, 32):
                j += 1
                rir_dir = os.path.join(path, foldername, str(i).zfill(2), "RIR")
                rir, fs = _load_but_rir_16k(rir_dir, only_v00=False)

                th, tt, _ = RIRestThTt(rir, fs)
                volume = volume_BUT(folder_no, commonpath)

                mic_meta_path = os.path.join(
                    path, foldername, str(i).zfill(2), "mic_meta.txt"
                )
                dist_rcv, azimuth, elevation = _read_but_mic_metadata(mic_meta_path, i)
                ori_src = torch.cat((azimuth.reshape(1), elevation.reshape(1))).round(
                    decimals=3
                )

                out_name = f"BUT_RIR_no{j}.wav"
                save_wav_pcm16(
                    os.path.join(savepath, "RIR.data", out_name),
                    rir.unsqueeze(0),
                    sample_rate=fs,
                )
                rows.append(
                    [
                        out_name,
                        room_ID_BUT(folder_no),
                        th.tolist(),
                        tt.tolist(),
                        volume.tolist(),
                        dist_rcv.tolist(),
                        ori_src.tolist(),
                    ]
                )

    manifest = pd.DataFrame(
        rows,
        columns=["RIR", "roomID", "Th", "Tt", "volume", "distRcv", "oriSrc"],
    )
    save_manifest_csv(
        manifest,
        os.path.join(savepath, "RIR.metadata", "ThTtDistRcvOriSrc_label.csv"),
        csv_savemode=csv_savemode,
    )
    print(
        f"RIRs saved in {savepath}/RIR.data and metadata saved in {savepath}/RIR.metadata"
    )


def readRIR_BUT_real_recording(
    path_retrans: str,
    path_rir: str,
    savepath: str,
    num_files: int = 100,
) -> None:
    """Read BUT ReverbDB RIRs and retransmitted LibriSpeech audio into train/val/test manifests."""
    sti_calculator = RapidSpeechTransmissionIndex()
    alcons_calculator = PercentageArticulationLoss()
    edt_calculator = EarlyDecayTime()
    c80_calculator = Clarity(clarity_mode="C80")
    c50_calculator = Clarity(clarity_mode="C50")
    d50_calculator = Definition()
    ts_calculator = CenterTime()

    j = 0
    n = 0
    rows = []
    random.seed(3407)
    for folder_no in _BUT_RETRANS_FOLDERS:
        print(f"Processing folder {folder_no}...")
        sub_folder = checkfolder_BUT(folder_no).lstrip("/")
        retrans_root = os.path.join(path_retrans, sub_folder)
        rir_root = os.path.join(path_rir, sub_folder)

        for foldername in sorted(os.listdir(retrans_root)):
            if not foldername.startswith("SpkID"):
                continue
            print(f"Processing speaker {foldername}...")
            for i in range(1, 32):
                retransed_path = os.path.join(
                    retrans_root,
                    foldername,
                    str(i).zfill(2),
                    "english/LibriSpeech/test-clean/",
                )
                matching_files = sorted(
                    str(x) for x in Path(retransed_path).rglob("*.wav")
                )
                real_audio_paths = matching_files[j * num_files : (j + 1) * num_files]
                if len(real_audio_paths) < num_files:
                    real_audio_paths = random.sample(matching_files, num_files)
                j += 1

                for subpath in real_audio_paths:
                    print(f"Processing audio file {subpath}...")
                    real_audio, fs_audio = load_audio(
                        os.path.join(retransed_path, subpath)
                    )
                    meta_info = os.path.splitext(os.path.basename(subpath))[0]
                    real_audio = real_audio.reshape(-1)
                    real_audio, fs_audio = resample_to_16k(real_audio, fs_audio)

                    audio_name = f"BUT_realRecording_no{n}.wav"
                    save_wav_pcm16(
                        os.path.join(savepath, "real_audio.data", audio_name),
                        real_audio.unsqueeze(0),
                        sample_rate=fs_audio,
                    )

                    rir_dir = os.path.join(rir_root, foldername, str(i).zfill(2), "RIR")
                    rir, fs = _load_but_rir_16k(rir_dir, only_v00=True)

                    th_t, tt_t, _ = RIRestThTt(rir, fs)
                    th = th_t.numpy().round(decimals=4)
                    tt = tt_t.numpy().round(decimals=4)

                    volume = volume_BUT(folder_no, path_rir)
                    v_log10 = np.log10(torch.prod(volume).numpy()).round(decimals=3)
                    v_ns = torch.prod(volume).numpy().round(decimals=0)

                    mic_meta_path = os.path.join(
                        rir_root, foldername, str(i).zfill(2), "mic_meta.txt"
                    )
                    dist_t, az_t, el_t = _read_but_mic_metadata(mic_meta_path, i)
                    dist_rcv = round(float(dist_t.item()), 3)
                    azimuth = round(float(az_t.round(decimals=3).item()), 3)
                    elevation = round(float(el_t.round(decimals=3).item()), 3)

                    sti_t = sti_calculator(rir, fs)
                    alcons_t = alcons_calculator(sti_t)
                    edt_t = edt_calculator(rir, fs)
                    assert isinstance(edt_t, torch.Tensor)
                    c80_t = c80_calculator(rir, fs)
                    c50_t = c50_calculator(rir, fs)
                    d50_t = d50_calculator(rir, fs) / 100
                    ts_t = ts_calculator(rir, fs)

                    rir_name = f"BUT_RIR_no{j}.wav"
                    save_wav_pcm16(
                        os.path.join(savepath, "RIR.data", rir_name),
                        rir.unsqueeze(0),
                        sample_rate=fs,
                    )

                    rows.append(
                        [
                            audio_name,
                            rir_name,
                            str(i).zfill(2),
                            meta_info,
                            foldername,
                            room_ID_BUT(folder_no),
                            th,
                            tt,
                            v_ns,
                            v_log10,
                            dist_rcv,
                            azimuth,
                            elevation,
                            round(float(sti_t.item()), 4),
                            round(float(alcons_t.item()), 4),
                            round(float(tt.tolist()), 4),
                            round(float(edt_t.item()), 4),
                            round(float(c80_t.item()), 4),
                            round(float(c50_t.item()), 4),
                            round(float(d50_t.item()), 4),
                            round(float(ts_t.item()), 4),
                        ]
                    )
                    n += 1

    manifest = pd.DataFrame(
        rows,
        columns=[
            "realRecording",
            "RIR",
            "No",
            "librispeech_metainfo",
            "spkID",
            "roomID",
            "Th",
            "Tt",
            "volume",
            "volume_log10",
            "distRcv",
            "azimuth",
            "elevation",
            "STI",
            "ALCONS",
            "T60",
            "EDT",
            "C80",
            "C50",
            "D50",
            "TS",
        ],
    )
    train_val_test, test_manifest = cast(
        tuple[pd.DataFrame, pd.DataFrame],
        skms.train_test_split(
            manifest,
            test_size=279 * 2,
            random_state=2406,
            stratify=manifest["RIR"],
        ),
    )
    train_manifest, val_manifest = cast(
        tuple[pd.DataFrame, pd.DataFrame],
        skms.train_test_split(
            train_val_test,
            test_size=279 * 2,
            random_state=2406,
            stratify=train_val_test["RIR"],
        ),
    )

    train_manifest = train_manifest.sample(frac=1, random_state=2406).reset_index(
        drop=True
    )
    val_manifest = val_manifest.sample(frac=1, random_state=2406).reset_index(drop=True)
    test_manifest = test_manifest.sample(frac=1, random_state=2406).reset_index(
        drop=True
    )

    meta_dir = os.path.join(savepath, "real_audio.metadata")
    os.makedirs(meta_dir, exist_ok=True)
    train_manifest.to_csv(os.path.join(meta_dir, "train_manifest.csv"), index=False)
    val_manifest.to_csv(os.path.join(meta_dir, "val_manifest.csv"), index=False)
    test_manifest.to_csv(os.path.join(meta_dir, "test_manifest.csv"), index=False)

    print(
        f"Real recordings saved in {savepath}/real_audio.data and metadata saved in {meta_dir}"
    )


def readRIR_BUT_retrans(
    path_retrans: str,
    path_rir: str,
    savepath: str,
    num_files: int = 1,
    csv_savemode: str = "w",
) -> None:
    """Read RIRs and sampled retransmitted speech from BUT ReverbDB."""
    j = 0
    n = 0
    rows = []
    random.seed(42)
    for folder_no in _BUT_RETRANS_FOLDERS:
        print(f"Processing folder {folder_no}...")
        sub_folder = checkfolder_BUT(folder_no).lstrip("/")
        retrans_root = os.path.join(path_retrans, sub_folder)
        rir_root = os.path.join(path_rir, sub_folder)

        for foldername in sorted(os.listdir(retrans_root)):
            if not foldername.startswith("SpkID"):
                continue
            for i in range(1, 32):
                j += 1
                retransed_path = os.path.join(
                    retrans_root,
                    foldername,
                    str(i).zfill(2),
                    "english/LibriSpeech/test-clean/",
                )
                matching_files = [str(x) for x in Path(retransed_path).rglob("*.wav")]
                retran_audio_paths = random.sample(matching_files, num_files)

                n += 1
                retran_audio, fs_audio = load_audio(
                    os.path.join(retransed_path, retran_audio_paths[0])
                )
                retran_audio = retran_audio.reshape(-1)
                retran_audio, fs_audio = resample_to_16k(retran_audio, fs_audio)

                audio_name = f"BUT_retrans_speech_no{n}.wav"
                save_wav_pcm16(
                    os.path.join(savepath, "retrans_audio.data", audio_name),
                    retran_audio.unsqueeze(0),
                    sample_rate=fs_audio,
                )

                rir_dir = os.path.join(rir_root, foldername, str(i).zfill(2), "RIR")
                rir, fs = _load_but_rir_16k(rir_dir, only_v00=True)

                th_t, tt_t, _ = RIRestThTt(rir, fs)
                th = th_t.numpy().round(decimals=4)
                tt = tt_t.numpy().round(decimals=4)

                volume = volume_BUT(folder_no, path_rir)
                v_log10 = np.log10(torch.prod(volume).numpy()).round(decimals=3)
                v_ns = torch.prod(volume).numpy().round(decimals=0)

                mic_meta_path = os.path.join(
                    rir_root, foldername, str(i).zfill(2), "mic_meta.txt"
                )
                dist_t, az_t, el_t = _read_but_mic_metadata(mic_meta_path, i)
                dist_rcv = round(float(dist_t.item()), 3)
                azimuth = round(float(az_t.round(decimals=3).item()), 3)
                elevation = round(float(el_t.round(decimals=3).item()), 3)

                rir_name = f"BUT_RIR_no{j}.wav"
                save_wav_pcm16(
                    os.path.join(savepath, "RIR.data", rir_name),
                    rir.unsqueeze(0),
                    sample_rate=fs,
                )

                rows.append(
                    [
                        audio_name,
                        rir_name,
                        str(i).zfill(2),
                        foldername,
                        room_ID_BUT(folder_no),
                        th,
                        tt,
                        v_ns,
                        v_log10,
                        dist_rcv,
                        azimuth,
                        elevation,
                    ]
                )

    manifest = pd.DataFrame(
        rows,
        columns=[
            "retrans_speech",
            "RIR",
            "No",
            "spkID",
            "roomID",
            "Th",
            "Tt",
            "volume",
            "volume_log10",
            "distRcv",
            "azimuth",
            "elevation",
        ],
    )
    manifest = manifest.sample(frac=1, random_state=42).reset_index(drop=True)
    save_manifest_csv(
        manifest,
        os.path.join(savepath, "retrans.metadata", "BUT_retrans.csv"),
        csv_savemode=csv_savemode,
    )
    print(
        f"RIRs saved in {savepath}/RIR.data and metadata saved in {savepath}/RIR.metadata"
    )


def readNoise_BUT(commonpath: str, savepath: str, csv_savemode: str = "w") -> None:
    """Read background noise recordings from BUT ReverbDB."""
    rows = []
    no = 0
    for folder_no in range(1, 10):
        path = os.path.join(commonpath, checkfolder_BUT(folder_no).lstrip("/"))
        place_name = _BUT_ROOMS[folder_no][0]
        for foldername in os.listdir(path):
            if not foldername.startswith("SpkID"):
                continue
            spk_id = foldername.split("_")[0]
            for i in range(1, 32):
                noise_dir = os.path.join(path, foldername, str(i).zfill(2), "silence")
                for filename in os.listdir(noise_dir):
                    if not filename.endswith("v00.wav"):
                        continue
                    noise_raw, fs = load_audio(os.path.join(noise_dir, filename))
                    noise_raw, fs = resample_to_16k(noise_raw, fs)
                    no += 1
                    out_name = f"BUT_No{no}.wav"
                    save_wav_pcm16(
                        os.path.join(savepath, "noise.data", out_name),
                        noise_raw,
                        sample_rate=fs,
                    )
                    rows.append([out_name, f"{place_name}_{spk_id}_No{i}"])

    noise_label = pd.DataFrame(rows, columns=["filename", "label"])
    save_manifest_csv(
        noise_label,
        os.path.join(savepath, "noise.metadata", "noise_label.csv"),
        csv_savemode=csv_savemode,
    )
