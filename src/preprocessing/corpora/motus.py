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

_MOTUS_RCV_POS = [1.8250, 2.0750, 1.4480]

_MOTUS_MIC_POSITIONS: dict[int, list[float]] = {
    1: [3.4620, 2.0750, 1.4480],
    2: [1.7470, 3.7380, 1.4480],
    3: [2.4830, 3.2950, 1.4480],
    4: [3.8810, 3.4370, 1.4480],
}

_MOTUS_AZIMUTHS: dict[int, float] = {
    1: 0.0,
    2: 0.5,
    3: 0.33,
    4: 0.25,
}


def micPos_Motus(posNo: int) -> torch.Tensor:
    """Calculate distance between receiver and loudspeaker position in Motus."""
    if posNo not in _MOTUS_MIC_POSITIONS:
        raise ValueError(f"Unknown Motus position: {posNo}")
    rcv_pos = torch.tensor(_MOTUS_RCV_POS)
    mic_pos = torch.tensor(_MOTUS_MIC_POSITIONS[posNo])
    d = torch.sqrt(torch.sum((rcv_pos - mic_pos) ** 2))
    return d.round(decimals=3)


def source_ori_Motus(posNo: int) -> torch.Tensor:
    """Return [azimuth, elevation] (normalized by pi) for a Motus loudspeaker position."""
    if posNo not in _MOTUS_AZIMUTHS:
        raise ValueError(f"Unknown Motus position: {posNo}")
    azimuth = torch.tensor(_MOTUS_AZIMUTHS[posNo]).reshape(1)
    elevation = torch.tensor(0.0).reshape(1)
    return torch.cat((azimuth, elevation)).round(decimals=3)


def volume_Motus() -> torch.Tensor:
    """Return Motus room dimensions [length, width, height] in meters."""
    return torch.tensor([4.9, 4.4, 2.9])


def room_ID_Motus() -> str:
    """Return canonical room ID for the Motus corpus."""
    return "rmID_2"


def readRIR_Motus(commonpath: str, savepath: str, csv_savemode: str = "w") -> None:
    """Read RIRs from the Motus database and export WAVs + metadata CSV."""
    folder = os.path.join(commonpath, "raw_rirs")
    i = 0
    rows = []
    files = sorted(os.listdir(folder))
    for filename in files:
        if filename.endswith("raw_rirs.wav"):
            i += 1
            filepath = os.path.join(folder, filename)
            rir, fs = load_audio(filepath)
            rir = rir[1, :].reshape(-1)
            rir, fs = resample_to_16k(rir, fs)

            th, tt, _ = RIRestThTt(rir, fs)
            mic_no = int(
                os.path.basename(filename).split("_raw_rirs.wav", 1)[0].split("_", 1)[1]
            )
            rcv_dist = micPos_Motus(mic_no)
            src_ori = source_ori_Motus(mic_no)
            volume = volume_Motus()

            out_name = f"Motus_RIR_no{i}.wav"
            save_wav_pcm16(
                os.path.join(savepath, "RIR.data", out_name),
                rir.unsqueeze(0),
                sample_rate=fs,
            )
            rows.append(
                [
                    out_name,
                    room_ID_Motus(),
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
