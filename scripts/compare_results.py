"""Compare baseline and candidate training logs."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path


VALID_PATTERN = re.compile(r"valid_acc=([0-9.]+) \| valid_macro_f1=([0-9.]+)")
TEST_PATTERN = re.compile(
    r"Test \| loss=([0-9.]+) \| accuracy=([0-9.]+) \| macro_f1=([0-9.]+)"
)


@dataclass(frozen=True)
class LogMetrics:
    best_valid_macro_f1: float
    test_accuracy: float
    test_macro_f1: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare two run.log files.")
    parser.add_argument("--baseline", required=True, help="Baseline run.log path.")
    parser.add_argument("--candidate", required=True, help="Candidate run.log path.")
    return parser.parse_args()


def parse_log(path: str | Path) -> LogMetrics:
    log_path = Path(path)
    if not log_path.exists():
        raise FileNotFoundError(f"Log file not found: {log_path}")

    lines = log_path.read_text(encoding="utf-8").splitlines()
    start_indices = [
        index for index, line in enumerate(lines) if "Start training" in line
    ]
    if start_indices:
        lines = lines[start_indices[-1] :]

    valid_scores: list[float] = []
    test_scores: list[tuple[float, float]] = []
    for line in lines:
        valid_match = VALID_PATTERN.search(line)
        if valid_match:
            valid_scores.append(float(valid_match.group(2)))

        test_match = TEST_PATTERN.search(line)
        if test_match:
            test_scores.append(
                (
                    float(test_match.group(2)),
                    float(test_match.group(3)),
                )
            )

    if not valid_scores:
        raise ValueError(f"No validation metrics found in {log_path}")
    if not test_scores:
        raise ValueError(f"No test metrics found in {log_path}")

    test_accuracy, test_macro_f1 = test_scores[-1]
    return LogMetrics(
        best_valid_macro_f1=max(valid_scores),
        test_accuracy=test_accuracy,
        test_macro_f1=test_macro_f1,
    )


def main() -> None:
    args = parse_args()
    baseline = parse_log(args.baseline)
    candidate = parse_log(args.candidate)

    print(
        f"{'Model':<32} {'Best Valid Macro-F1':>20} "
        f"{'Test Accuracy':>15} {'Test Macro-F1':>15}"
    )
    print(
        f"{'CNN-BiLSTM':<32} {baseline.best_valid_macro_f1:>20.4f} "
        f"{baseline.test_accuracy:>15.4f} {baseline.test_macro_f1:>15.4f}"
    )
    print(
        f"{'CNN-BiLSTM-Attention+GloVe':<32} "
        f"{candidate.best_valid_macro_f1:>20.4f} "
        f"{candidate.test_accuracy:>15.4f} {candidate.test_macro_f1:>15.4f}"
    )
    print()
    print(f"Delta Test Accuracy: {candidate.test_accuracy - baseline.test_accuracy:+.4f}")
    print(f"Delta Test Macro-F1: {candidate.test_macro_f1 - baseline.test_macro_f1:+.4f}")


if __name__ == "__main__":
    main()
