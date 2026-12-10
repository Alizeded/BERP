import argparse

import rootutils
import torch

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.preprocessing.corpora.but import readRIR_BUT_real_recording  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract BUT ReverbDB real recordings and acoustic labels."
    )
    parser.add_argument(
        "--retrans-path",
        type=str,
        default="./data/Librispeech_test_clean_retransmission",
    )
    parser.add_argument("--rir-path", type=str, default="./data/BUT_ReverbDB")
    parser.add_argument(
        "--save-path", type=str, default="./data/BUT_real_recording_11160samples"
    )
    parser.add_argument("--num-files", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2036)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    readRIR_BUT_real_recording(
        path_retrans=args.retrans_path,
        path_rir=args.rir_path,
        num_files=args.num_files,
        savepath=args.save_path,
    )


if __name__ == "__main__":
    main()
