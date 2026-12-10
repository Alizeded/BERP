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

_ARNI_FOLDERS: dict[int, str] = {
    1: "/IR_Arni_upload_numClosed_0-5/",
    2: "/IR_Arni_upload_numClosed_6-15/",
    3: "/IR_Arni_upload_numClosed_16-25/",
    4: "/IR_Arni_upload_numClosed_26-35/",
    5: "/IR_Arni_upload_numClosed_36-45/",
    6: "/IR_Arni_upload_numClosed_46-55/",
}

_ARNI_POS_OFFSETS: dict[int, tuple[int, int, int]] = {
    1: (890 - 240 - 175, 200 - 180, 135 - 143),
    2: (890 - 240 - 200, 630 - 149 - 180, 139 - 143),
    3: (445 - 240, 630 - 250 - 180, 144 - 143),
    4: (130 - 240, 315 - 180, 154 - 143),
    5: (381 - 240, 145 - 180, 154 - 143),
}


def micPos_Arni(posNo: int) -> torch.Tensor:
    """Calculate source-to-microphone distance (m) for an Arni microphone index."""
    if posNo not in _ARNI_POS_OFFSETS:
        raise ValueError(f"Unknown Arni microphone position: {posNo}")
    dx, dy, dz = _ARNI_POS_OFFSETS[posNo]
    d = torch.sqrt(torch.as_tensor(dx**2 + dy**2 + dz**2)) / 100
    return d.round(decimals=3)


def foldercheck_Arni(folderNo: int) -> str:
    """Return relative subfolder path for an Arni folder index."""
    if folderNo not in _ARNI_FOLDERS:
        raise ValueError(f"Unknown Arni folder index: {folderNo}")
    return _ARNI_FOLDERS[folderNo]


def micOri_Arni(posNo: int) -> torch.Tensor:
    """Compute [azimuth, elevation] (normalized by pi) for an Arni microphone index."""
    if posNo not in _ARNI_POS_OFFSETS:
        raise ValueError(f"Unknown Arni microphone position: {posNo}")
    dx, dy, dz = _ARNI_POS_OFFSETS[posNo]
    azimuth = (torch.arctan(torch.tensor(dy) / torch.tensor(dx)) / torch.pi).reshape(1)
    adjacent_e = torch.sqrt(torch.tensor(dx**2 + dy**2))
    elevation = (torch.arctan(torch.tensor(dz) / adjacent_e) / torch.pi).reshape(1)
    return torch.cat((azimuth, elevation)).round(decimals=3)


def volume_Arni() -> torch.Tensor:
    """Return Arni room dimensions [length, width, height] in meters."""
    return torch.tensor([8.9, 6.3, 3.6])


def room_ID_Arni() -> str:
    """Return canonical room ID for the Arni corpus."""
    return "rmID_1"


def readRIR_Arni(commonpath: str, savepath: str, csv_savemode: str = "w") -> None:
    """Read RIRs from the Arni database (folders 1..6) and export WAVs + metadata CSV."""
    i = 0
    rows = []
    for folder_no in range(1, 7):
        subpath = foldercheck_Arni(folder_no)
        folder = os.path.join(commonpath, subpath.lstrip("/"))
        for filename in os.listdir(folder):
            if filename.endswith("sweep_3.wav"):
                i += 1
                filepath = os.path.join(folder, filename)
                rir, fs = load_audio(filepath)
                rir = rir.reshape(-1)
                rir, fs = resample_to_16k(rir, fs)

                th, tt, _ = RIRestThTt(rir, fs)
                mic_no = int(
                    os.path.basename(filename).split("mic_", 1)[1].split("_sweep", 1)[0]
                )
                rcv_dist = micPos_Arni(mic_no)
                src_ori = micOri_Arni(mic_no)
                volume = volume_Arni()

                out_name = f"Arni_RIR_no{i}.wav"
                save_wav_pcm16(
                    os.path.join(savepath, "RIR.data", out_name),
                    rir.unsqueeze(0),
                    sample_rate=fs,
                )
                rows.append(
                    [
                        out_name,
                        room_ID_Arni(),
                        th.tolist(),
                        tt.tolist(),
                        volume.tolist(),
                        rcv_dist.tolist(),
                        src_ori.tolist(),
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
