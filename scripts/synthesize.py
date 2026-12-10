import argparse
import os

import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.preprocessing.synthesizer import (  # noqa: E402
    synthesize_mixed_occupancy_speech,
    synthesize_recorded_rir_speech,
    synthesize_simulated_rir_speech,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified BERP reverberant & mixed occupancy speech synthesis CLI."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # rir-speech subcommand
    rir_parser = subparsers.add_parser(
        "rir-speech",
        help="Convolve recorded RIRs with speech and add noise across SNR levels.",
    )
    rir_parser.add_argument("--data-dir", type=str, default="./data")
    rir_parser.add_argument("--output-dir", type=str, default=None)
    rir_parser.add_argument("--speech-manifest", type=str, default=None)
    rir_parser.add_argument("--rir-manifest", type=str, default=None)
    rir_parser.add_argument("--rir-data-dir", type=str, default=None)
    rir_parser.add_argument("--noise-manifest", type=str, default=None)
    rir_parser.add_argument("--noise-data-dir", type=str, default=None)
    rir_parser.add_argument("--workers", type=int, default=None)
    rir_parser.add_argument("--seed", type=int, default=2036)

    # sim-rir-speech subcommand
    sim_parser = subparsers.add_parser(
        "sim-rir-speech",
        help="Simulate ShoeBox RIRs via pyroomacoustics and convolve speech + noise.",
    )
    sim_parser.add_argument(
        "--split", type=str, choices=["train", "val"], default="train"
    )
    sim_parser.add_argument("--data-dir", type=str, default="./data")
    sim_parser.add_argument("--output-dir", type=str, default=None)
    sim_parser.add_argument("--speech-manifest", type=str, default=None)
    sim_parser.add_argument("--sim-rir-manifest", type=str, default=None)
    sim_parser.add_argument("--noise-manifest", type=str, default=None)
    sim_parser.add_argument("--noise-data-dir", type=str, default=None)
    sim_parser.add_argument("--start-index", type=int, default=None)
    sim_parser.add_argument("--seed", type=int, default=None)

    # mixed-speech subcommand
    mix_parser = subparsers.add_parser(
        "mixed-speech",
        help="Synthesize multi-speaker occupancy mixtures with optional noise.",
    )
    mix_parser.add_argument("--with-noise", action="store_true", default=False)
    mix_parser.add_argument(
        "--distribution", type=str, choices=["gmm", "uniform"], default="gmm"
    )
    mix_parser.add_argument("--data-dir", type=str, default="./data")
    mix_parser.add_argument("--output-dir", type=str, default=None)
    mix_parser.add_argument("--mask-dir", type=str, default=None)
    mix_parser.add_argument("--rir-manifest", type=str, default=None)
    mix_parser.add_argument("--rir-data-dir", type=str, default=None)
    mix_parser.add_argument("--speech-manifest", type=str, default=None)
    mix_parser.add_argument("--occupancy-manifest", type=str, default=None)
    mix_parser.add_argument("--noise-manifest", type=str, default=None)
    mix_parser.add_argument("--noise-data-dir", type=str, default=None)
    mix_parser.add_argument("--early-cutoff-sec", type=float, default=None)
    mix_parser.add_argument("--workers", type=int, default=None)
    mix_parser.add_argument("--seed", type=int, default=2036)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    data_dir = args.data_dir
    rir_manifest_default = os.path.join(
        data_dir, "RIR_aggregated/RIR.metadata/RIRLabelAugmentV2.csv"
    )
    rir_data_default = os.path.join(data_dir, "RIR_aggregated/RIR.data")
    noise_manifest_default = os.path.join(
        data_dir, "noise_dataset/noise.metadata/noise_label.csv"
    )
    noise_data_default = os.path.join(data_dir, "noise_dataset/noise.data")

    if args.command == "rir-speech":
        synthesize_recorded_rir_speech(
            speech_manifest_path=args.speech_manifest
            or os.path.join(data_dir, "LibriSpeech/audio_long_manifest.csv"),
            rir_manifest_path=args.rir_manifest or rir_manifest_default,
            rir_data_dir=args.rir_data_dir or rir_data_default,
            noise_manifest_path=args.noise_manifest or noise_manifest_default,
            noise_data_dir=args.noise_data_dir or noise_data_default,
            output_dir=args.output_dir or os.path.join(data_dir, "noiseReverbSpeech"),
            workers=args.workers,
            seed=args.seed,
        )
    elif args.command == "sim-rir-speech":
        output_dir = args.output_dir or os.path.join(data_dir, "noiseReverbSpeech")
        synthesize_simulated_rir_speech(
            split=args.split,
            speech_manifest_path=args.speech_manifest
            or os.path.join(data_dir, "LibriSpeech/audio_long_manifest_local.csv"),
            sim_rir_manifest_path=args.sim_rir_manifest
            or os.path.join(
                data_dir, "noiseReverbSpeech", f"{args.split}_manifest_RIR_sim.csv"
            ),
            noise_manifest_path=args.noise_manifest or noise_manifest_default,
            noise_data_dir=args.noise_data_dir or noise_data_default,
            output_dir=output_dir,
            start_index=args.start_index,
            seed=args.seed,
        )
    elif args.command == "mixed-speech":
        synthesize_mixed_occupancy_speech(
            with_noise=args.with_noise,
            distribution=args.distribution,
            rir_manifest_path=args.rir_manifest or rir_manifest_default,
            rir_data_dir=args.rir_data_dir or rir_data_default,
            speech_manifest_path=args.speech_manifest
            or os.path.join(data_dir, "LibriSpeech/LibriSpeech_label.csv"),
            occupancy_manifest_path=args.occupancy_manifest,
            mask_dir=args.mask_dir or os.path.join(data_dir, "LibriSpeech/mask"),
            noise_manifest_path=args.noise_manifest or noise_manifest_default,
            noise_data_dir=args.noise_data_dir or noise_data_default,
            output_dir=args.output_dir
            or os.path.join(
                data_dir,
                "mixed_speech_noise" if args.with_noise else "mixed_speech",
            ),
            early_cutoff_sec=args.early_cutoff_sec,
            workers=args.workers,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
