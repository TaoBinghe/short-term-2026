"""Command-line entry point for AG News CNN-BiLSTM."""

from __future__ import annotations

import argparse

from utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CNN-BiLSTM models for AG News text classification.",
    )
    parser.add_argument(
        "--mode",
        choices=["train", "test"],
        required=True,
        help="Run mode.",
    )
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint path for test mode.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    if args.mode == "train":
        from train import run_train

        run_train(config)
    elif args.mode == "test":
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required when --mode test")
        from train import run_test

        run_test(config, args.checkpoint)


if __name__ == "__main__":
    main()
