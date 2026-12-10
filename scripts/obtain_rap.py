import argparse
import os

import pandas as pd
import rootutils
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
)

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.audio_features import load_audio  # noqa: E402
from src.utils.AcousticParameterUtils import AcousticParameterAnalyzer  # noqa: E402

RAP_COLUMN_ORDER: tuple[tuple[str, str], ...] = (
    ("STI", "sti"),
    ("ALCONS", "alcons"),
    ("T60", "tr"),
    ("EDT", "edt"),
    ("C80", "c80"),
    ("C50", "c50"),
    ("D50", "d50"),
    ("TS", "ts"),
)


def annotate_split_rap(
    reverb_dir: str,
    rir_data_dir: str,
    split: str,
    analyzer: AcousticParameterAnalyzer,
) -> pd.DataFrame:
    """Compute RAP labels for ``split`` RIRs and write ``{split}_manifest_alt.csv``."""
    rir_manifest = pd.read_csv(os.path.join(reverb_dir, f"{split}_manifest_RIR.csv"))
    manifest = pd.read_csv(os.path.join(reverb_dir, f"{split}_manifest.csv"))

    collected: dict[str, list[float]] = {col: [] for col, _ in RAP_COLUMN_ORDER}

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TimeRemainingColumn(),
        TaskProgressColumn(),
        MofNCompleteColumn(),
    ) as progress:
        task = progress.add_task(
            f"[green]Processing {split}...", total=len(rir_manifest)
        )
        for i in range(len(rir_manifest)):
            progress.update(task, advance=1)
            rir_rel_path = str(rir_manifest["RIR"].iloc[i])
            rir, fs = load_audio(os.path.join(rir_data_dir, rir_rel_path))
            rir = (
                rir.squeeze(0) if rir.ndim == 2 and rir.size(0) == 1 else rir.squeeze()
            )

            metrics = analyzer.analyze(rir, sample_rate=fs)
            collected["STI"].append(round(metrics["sti"], 4))
            collected["ALCONS"].append(round(metrics["alcons"], 4))
            collected["T60"].append(round(float(rir_manifest.iloc[i]["Tt"]), 4))
            collected["EDT"].append(round(metrics["edt"], 4))
            collected["C80"].append(round(metrics["c80"], 4))
            collected["C50"].append(round(metrics["c50"], 4))
            collected["D50"].append(round(metrics["d50"] / 100.0, 4))
            collected["TS"].append(round(metrics["ts"], 4))

    insert_base = min(15, len(manifest.columns))
    for offset, (col, _) in enumerate(RAP_COLUMN_ORDER):
        if col in manifest.columns:
            manifest[col] = collected[col]
        else:
            manifest.insert(
                min(insert_base + offset, len(manifest.columns)), col, collected[col]
            )

    out_path = os.path.join(reverb_dir, f"{split}_manifest_alt.csv")
    manifest.to_csv(out_path, index=False)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute Room Acoustic Parameters (RAP) for BERP split manifests."
    )
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--reverb-dir", type=str, default=None)
    parser.add_argument("--rir-data-dir", type=str, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    reverb_dir = args.reverb_dir or os.path.join(args.data_dir, "noiseReverbSpeech")
    rir_data_dir = args.rir_data_dir or os.path.join(
        args.data_dir, "RIR_aggregated", "RIR.data"
    )

    analyzer = AcousticParameterAnalyzer()
    for split in ("train", "val", "test"):
        annotate_split_rap(
            reverb_dir=reverb_dir,
            rir_data_dir=rir_data_dir,
            split=split,
            analyzer=analyzer,
        )


if __name__ == "__main__":
    main()
