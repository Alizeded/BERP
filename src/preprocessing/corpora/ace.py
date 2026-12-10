import os

import pandas as pd
import torch

from src.preprocessing.corpora._io import (
    load_audio,
    resample_to_16k,
    save_manifest_csv,
    save_wav_pcm16,
)
from src.utils.AcousticParameterUtils import RIRestThTt

_ACE_ROOMS: dict[int, tuple[str, str, list[float]]] = {
    1: ("/Building_Lobby", "rmID_12", [5.13, 4.47, 3.2]),
    2: ("/Lecture_Room_1", "rmID_13", [9.73, 6.93, 2.9]),
    3: ("/Lecture_Room_2", "rmID_14", [9.29, 13.556, 2.9]),
    4: ("/Meeting_Room_1", "rmID_15", [5.11, 6.61, 3.0]),
    5: ("/Meeting_Room_2", "rmID_16", [9.07, 10.32, 2.6]),
    6: ("/Office_1", "rmID_17", [4.83, 3.32, 2.9]),
    7: ("/Office_2", "rmID_18", [5.10, 3.32, 2.9]),
}

_ACE_POS_OFFSETS: dict[tuple[int, int], tuple[float, float]] = {
    (1, 1): (61 - 200, 198 - 233),
    (1, 2): (61 - 349, 198 - 225),
    (2, 1): (373 - 344, 365 - 280),
    (2, 2): (373 - 352, 365 - 107),
    (3, 1): (314 - 547, 603 - 509),
    (3, 2): (314 - 547, 603 - 393),
    (4, 1): (125.9 - 273.6, 139.4 - 82),
    (4, 2): (125.9 - 395.6, 139.4 - 85),
    (5, 1): (407 - 399, 465 - 300),
    (5, 2): (407 - 399, 465 - 200),
    (6, 1): (104 - 215, 206 - 229),
    (6, 2): (104 - 369, 206 - 215),
    (7, 1): (173 - 262, 141 - 125),
    (7, 2): (173 - 416, 141 - 225),
}


def checkfolder_ACE(folderNo: int) -> str:
    """Return relative folder path for an ACE room index."""
    if folderNo not in _ACE_ROOMS:
        raise ValueError(f"Unknown ACE folder index: {folderNo}")
    return _ACE_ROOMS[folderNo][0]


def volume_ACE(folderNo: int) -> torch.Tensor:
    """Return rounded room dimensions [length, width, height] for an ACE room index."""
    if folderNo not in _ACE_ROOMS:
        raise ValueError(f"Unknown ACE folder index: {folderNo}")
    return torch.tensor(_ACE_ROOMS[folderNo][2]).round(decimals=1)


def micPos_ACE(folderNo: int, micNo: int) -> torch.Tensor:
    """Calculate source-to-microphone distance (m) for an ACE room and mic index."""
    key = (folderNo, micNo)
    if key not in _ACE_POS_OFFSETS:
        raise ValueError(f"Unknown ACE (folderNo, micNo): {key}")
    dx, dy = _ACE_POS_OFFSETS[key]
    d = torch.sqrt(torch.tensor(dx**2 + dy**2)) / 100
    return d.round(decimals=3)


def micOri_ACE(folderNo: int, micNo: int) -> torch.Tensor:
    """Compute [azimuth, elevation] (normalized by pi) for an ACE room and mic index."""
    key = (folderNo, micNo)
    if key not in _ACE_POS_OFFSETS:
        raise ValueError(f"Unknown ACE (folderNo, micNo): {key}")
    adjacent_a, opposite_a = _ACE_POS_OFFSETS[key]
    azimuth = (
        torch.arctan(torch.tensor(opposite_a) / torch.tensor(adjacent_a)) / torch.pi
    )
    ori = torch.cat((azimuth.reshape(1), torch.tensor(0.0).reshape(1)))
    return ori.round(decimals=3)


def rm_ID_ACE(folderNo: int) -> str:
    """Return canonical room ID for an ACE room index."""
    if folderNo not in _ACE_ROOMS:
        raise ValueError(f"Unknown ACE folder index: {folderNo}")
    return _ACE_ROOMS[folderNo][1]


def readRIR_ACE(commonpath: str, savepath: str, csv_savemode: str = "w") -> None:
    """Read RIRs from the ACE database and export WAVs + metadata CSV."""
    j = 0
    rows = []
    for folder_no in range(1, 8):
        path = os.path.join(commonpath, checkfolder_ACE(folder_no).lstrip("/"))
        mic_nos = sorted(os.listdir(path))
        if len(mic_nos) == 3:
            mic_nos = mic_nos[1:]
        for no in mic_nos:
            rir_path = os.path.join(path, no)
            for rir_filename in os.listdir(rir_path):
                if rir_filename.endswith("RIR.wav"):
                    j += 1
                    rir, fs = load_audio(os.path.join(rir_path, rir_filename))
                    rir = rir.reshape(-1)
                    rir, fs = resample_to_16k(rir, fs)

                    th, tt, _ = RIRestThTt(rir, fs)
                    volume = volume_ACE(folder_no)
                    dist_rcv = micPos_ACE(folder_no, int(no))
                    ori_src = micOri_ACE(folder_no, int(no))
                    rm_id = rm_ID_ACE(folder_no)

                    out_name = f"ACE_RIR_no{j}.wav"
                    save_wav_pcm16(
                        os.path.join(savepath, "RIR.data", out_name),
                        rir.unsqueeze(0),
                        sample_rate=fs,
                    )
                    rows.append(
                        [
                            out_name,
                            rm_id,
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
