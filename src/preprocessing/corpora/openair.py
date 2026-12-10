import ast
import os
from dataclasses import dataclass

import pandas as pd
import torch

from src.preprocessing.corpora._io import (
    load_audio,
    resample_to_16k,
    save_manifest_csv,
    save_wav_pcm16,
)
from src.utils.AcousticParameterUtils import RIRestThTt


@dataclass(frozen=True)
class _OpenAIRRoom:
    room_id: str
    volume: float
    dist_rcv: float | None | dict[str, float | None]


def _st_margarets_files() -> dict[str, float | None]:
    base_distances: dict[int, float] = {
        1: 11.0,
        2: 9.9,
        3: 9.0,
        4: 8.5,
        5: 8.5,
        6: 9.0,
        7: 9.9,
        8: 11.0,
        9: 12.3,
        10: 7.8,
        11: 6.1,
        12: 4.6,
        13: 3.6,
        14: 3.5,
        15: 4.5,
        16: 6.0,
        17: 7.7,
        18: 9.6,
        19: 8.6,
        20: 6.0,
        21: 6.0,
        22: 5.7,
        23: 6.0,
        24: 6.6,
        25: 8.8,
        26: 9.8,
    }
    files: dict[str, float | None] = {}
    for cfg in ("1st", "2nd", "3rd"):
        for r_idx, dist in base_distances.items():
            resolved = dist
            if cfg in ("2nd", "3rd"):
                if r_idx == 7:
                    resolved = 9.8
                elif r_idx == 20:
                    resolved = 7.7
            files[f"r{r_idx}_{cfg}_configuration.wav"] = resolved
    return files


def _tvisongur_files() -> dict[str, float | None]:
    names = {1: "fa", 2: "la", 3: "si", 4: "do", 5: "mi"}
    pair_distances: dict[tuple[int, int], float] = {
        (1, 2): 3.23,
        (1, 3): 4.85,
        (1, 4): 4.73,
        (1, 5): 2.85,
        (2, 3): 2.68,
        (2, 4): 4.22,
        (2, 5): 2.37,
        (3, 4): 2.43,
        (3, 5): 2.20,
        (4, 5): 2.12,
    }
    files: dict[str, float | None] = {}
    for (src, rcv), dist in pair_distances.items():
        s_name, r_name = names[src], names[rcv]
        files[f"source{src}dome{s_name}receiver{rcv}dome{r_name}bformat.wav"] = dist
        files[f"source{rcv}dome{r_name}receiver{src}dome{s_name}bformat.wav"] = dist
    return files


_OPENAIR_ROOMS: dict[str, _OpenAIRRoom] = {
    "arthur-sykes-rymer-auditorium-university-york": _OpenAIRRoom(
        room_id="rmID_19",
        volume=1560.0,
        dist_rcv={
            "s1r2.wav": 7.6,
            "s1r4.wav": 12.9,
            "s1r7.wav": 3.3,
            "s2r4.wav": 13.5,
            "s2r6.wav": 9.5,
            "s2r7.wav": 4.1,
        },
    ),
    "central-hall-university-york": _OpenAIRRoom(
        room_id="rmID_20", volume=8000.0, dist_rcv=None
    ),
    "dixon-studio-theatre-university-york": _OpenAIRRoom(
        room_id="rmID_21",
        volume=908.23,
        dist_rcv={
            "r1_rir_bformat.wav": 6.4,
            "r2_rir_bformat.wav": 6.1,
            "r3_rir_bformat.wav": 5.5,
            "r4_rir_bformat.wav": 2.3,
            "r5_rir_bformat.wav": 9.2,
        },
    ),
    "genesis-6-studio-live-room-drum-set": _OpenAIRRoom(
        room_id="rmID_22",
        volume=35.2,
        dist_rcv={
            "kick_ir.wav": 2.46,
            "snare_ir.wav": 2.46,
            "toma_ir.wav": 2.21,
            "tomb_ir.wav": 2.23,
            "tomc_ir.wav": 2.41,
            "hh_ir.wav": 2.46,
            "crash_ir.wav": 2.13,
            "ride_ir.wav": 2.17,
        },
    ),
    "heslington-church-vaa-group-2": _OpenAIRRoom(
        room_id="rmID_23",
        volume=2000.0,
        dist_rcv={
            "impulseresponseheslingtonchurch-001.wav": 4.5,
            "impulseresponseheslingtonchurch-002.wav": 5.0,
            "impulseresponseheslingtonchurch-003.wav": 4.1,
            "impulseresponseheslingtonchurch-004.wav": 4.1,
            "impulseresponseheslingtonchurch-005.wav": 4.5,
            "impulseresponseheslingtonchurch-006.wav": 11.0,
            "impulseresponseheslingtonchurch-007.wav": 12.1,
        },
    ),
    "r1-nuclear-reactor-hall": _OpenAIRRoom(
        room_id="rmID_24",
        volume=3500.0,
        dist_rcv={"r1_bformat.wav": 14.88, "r1_bformat-48k.wav": 14.88},
    ),
    "ron-cooke-hub-university-york": _OpenAIRRoom(
        room_id="rmID_25",
        volume=18000.0,
        dist_rcv={
            "fsfr.wav": 12.6,
            "fssr.wav": 12.6,
            "fstr.wav": 34.7,
            "ssfr.wav": 13.8,
            "sssr.wav": 15.9,
            "sstr.wav": 18.0,
            "tsfr.wav": 33.0,
            "tsfthr.wav": 11.0,
            "tssr.wav": 32.0,
            "tstr_ir.wav": 4.5,
        },
    ),
    "shrine-and-parish-church-all-saints-north-street-_": _OpenAIRRoom(
        room_id="rmID_26",
        volume=2398.8,
        dist_rcv={
            "r1_90_bformat.wav": 12.25,
            "r2_90_bformat.wav": 12.28,
            "r3_90_bformat.wav": 12.4,
            "r4_90_bformat.wav": 13.45,
            "r5_90_bformat.wav": 5.2,
            "r6_90_bformat.wav": 4.5,
        },
    ),
    "sports-centre-university-york": _OpenAIRRoom(
        room_id="rmID_27", volume=9000.0, dist_rcv=None
    ),
    "spring-lane-building-university-york": _OpenAIRRoom(
        room_id="rmID_28",
        volume=6000.0,
        dist_rcv={
            "sp1_mp1_ir_bformat_trimmed.wav": 5.1,
            "sp1_mp2_ir_bformat_trimmed.wav": 8.9,
            "sp1_mp3_ir_bformat_trimmed.wav": 9.0,
            "sp1_mp4_ir_bformat_trimmed.wav": 16.7,
            "sp1_mp5_ir_bformat_trimmed.wav": 4.0,
            "sp2_mp1_ir_bformat_trimmed.wav": 5.9,
            "sp2_mp2_ir_bformat_trimmed.wav": 14.2,
            "sp2_mp3_ir_bformat_trimmed.wav": 21.6,
            "sp2_mp4_ir_bformat_trimmed.wav": 10.0,
            "stairwell_ir_bformat_trimmed.wav": None,
        },
    ),
    "st-andrews-church": _OpenAIRRoom(room_id="rmID_29", volume=2600.0, dist_rcv=11.5),
    "st-margarets-church-national-centre-early-music": _OpenAIRRoom(
        room_id="rmID_30", volume=3600.0, dist_rcv=_st_margarets_files()
    ),
    "st-margarets-church-ncem-5-piece-band-spatial-measurements": _OpenAIRRoom(
        room_id="rmID_31", volume=1500.0, dist_rcv=None
    ),
    "st-marys-abbey-reconstruction": _OpenAIRRoom(
        room_id="rmID_32",
        volume=47000.0,
        dist_rcv={
            "phase1_bformat.wav": 45.0,
            "phase2_bformat.wav": 45.0,
            "phase3_bformat.wav": 45.0,
            "phase1_bformat_catt.wav": 45.0,
        },
    ),
    "st-patricks-church-patrington": _OpenAIRRoom(
        room_id="rmID_33",
        volume=8000.0,
        dist_rcv={
            "soundfield_s1r1.wav": 18.5,
            "soundfield_s2r2.wav": 8.7,
            "soundfield_s3r3.wav": 8.3,
        },
    ),
    "terrys-factory-warehouse": _OpenAIRRoom(
        room_id="rmID_34", volume=4500.0, dist_rcv=28.35
    ),
    "terrys-typing-room": _OpenAIRRoom(room_id="rmID_35", volume=3500.0, dist_rcv=8.86),
    "usina-del-arte-symphony-hall": _OpenAIRRoom(
        room_id="rmID_36", volume=15700.0, dist_rcv=None
    ),
    "tvisongur-sound-sculpture-iceland-model": _OpenAIRRoom(
        room_id="rmID_37", volume=100.41, dist_rcv=_tvisongur_files()
    ),
    "tyndall-bruce-monument": _OpenAIRRoom(
        room_id="rmID_38", volume=40.0, dist_rcv=2.3
    ),
    "york-guildhall-council-chamber": _OpenAIRRoom(
        room_id="rmID_39",
        volume=1140.0,
        dist_rcv={
            "councilchamber_s1_r1_ir_1_96000.wav": 12.0,
            "councilchamber_s1_r2_ir_1_96000.wav": 9.0,
            "councilchamber_s1_r3_ir_1_96000.wav": 9.0,
            "councilchamber_s1_r4_ir_1_96000.wav": 7.0,
            "councilchamber_s2_r1_ir_1_96000.wav": 6.0,
            "councilchamber_s2_r2_ir_1_96000.wav": 4.5,
            "councilchamber_s2_r3_ir_1_96000.wav": 3.0,
            "councilchamber_s2_r4_ir_1_96000.wav": 3.0,
            "councilchamber_s3_r1_ir_1_96000.wav": 6.0,
            "councilchamber_s3_r2_ir_1_96000.wav": 3.0,
            "councilchamber_s3_r3_ir_1_96000.wav": 4.5,
            "councilchamber_s3_r4_ir_1_96000.wav": 3.0,
        },
    ),
}


def checkfolder_OpenAIR(
    path: str, filename: str, foldername: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
    """Resolve volume, distance, source orientation, and roomID for an OpenAIR RIR file."""
    label_rir = pd.read_csv(
        os.path.join(path, "RIR.metadata", "ThTtDistRcvOriSrc_label.csv")
    )
    ori_series = label_rir["oriSrc"].apply(ast.literal_eval)
    ori_src = torch.tensor(ori_series.tolist())
    dist_series = torch.tensor(label_rir["distRcv"].tolist())

    mean_ori_src = ori_src.mean(dim=0)
    median_dist_rcv = dist_series.median()

    if foldername not in _OPENAIR_ROOMS:
        raise ValueError(f"Unknown OpenAIR foldername: {foldername}")

    spec = _OPENAIR_ROOMS[foldername]
    volume = torch.tensor(spec.volume)

    if isinstance(spec.dist_rcv, dict):
        if filename not in spec.dist_rcv:
            raise ValueError(f"filename not found: {foldername}/{filename}")
        dist_val = spec.dist_rcv[filename]
        dist_rcv = median_dist_rcv if dist_val is None else torch.tensor(dist_val)
    elif spec.dist_rcv is None:
        dist_rcv = median_dist_rcv
    else:
        dist_rcv = torch.tensor(spec.dist_rcv)

    return (
        volume.round(decimals=1),
        dist_rcv.round(decimals=3),
        mean_ori_src.round(decimals=3),
        spec.room_id,
    )


def readRIR_OpenAIR(
    commonpath: str, rootpath: str, savepath: str, csv_savemode: str = "w"
) -> None:
    """Read RIRs from the OpenAIR database and export WAVs + metadata CSV."""
    rows = []
    j = 0
    for building in sorted(os.listdir(commonpath)):
        bformat_dir = os.path.join(commonpath, building, "b-format")
        for filename in sorted(os.listdir(bformat_dir)):
            if not filename.endswith(".wav"):
                continue
            j += 1
            rir, fs = load_audio(os.path.join(bformat_dir, filename))
            rir, fs = resample_to_16k(rir, fs)
            rir = rir[0, :]

            th, tt, _ = RIRestThTt(rir, fs)
            volume, dist_rcv, ori_src, rm_id = checkfolder_OpenAIR(
                rootpath, filename, building
            )

            out_name = f"OpenAIR_No{j}.wav"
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
