"""Export confusion matrix and misclassified AG News samples."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.dataset import build_dataloaders
from train import build_model, load_checkpoint, resolve_device
from utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze classification errors for a trained checkpoint.",
    )
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint path.")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for confusion matrix and error CSV files.",
    )
    parser.add_argument(
        "--true-label",
        default="Business",
        help="True label to filter for a focused error CSV.",
    )
    parser.add_argument(
        "--pred-label",
        default="Sci/Tech",
        help="Predicted label to filter for a focused error CSV.",
    )
    return parser.parse_args()


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[list[int], list[int], list[float]]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    confidences: list[float] = []

    for batch in tqdm(data_loader, desc="predict", leave=False):
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        logits = model(input_ids)
        probabilities = torch.softmax(logits, dim=-1)
        confidence, predictions = torch.max(probabilities, dim=-1)

        y_true.extend(labels.cpu().tolist())
        y_pred.extend(predictions.cpu().tolist())
        confidences.extend(confidence.cpu().tolist())

    return y_true, y_pred, confidences


def build_confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
    num_classes: int,
) -> list[list[int]]:
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[true_label][pred_label] += 1
    return matrix


def write_confusion_matrix(
    path: Path,
    matrix: list[list[int]],
    labels: list[str],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["true\\pred", *labels])
        for label, row in zip(labels, matrix):
            writer.writerow([label, *row])


def write_errors(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    fieldnames = [
        "index",
        "true_label",
        "pred_label",
        "confidence",
        "text",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(config["train"]["device"])
    data = build_dataloaders(config)
    model = build_model(config, vocab_size=len(data.vocab)).to(device)
    checkpoint = load_checkpoint(args.checkpoint, device)
    model.load_state_dict(checkpoint["model_state_dict"])

    y_true, y_pred, confidences = predict(model, data.test_loader, device)
    labels = data.labels
    matrix = build_confusion_matrix(y_true, y_pred, num_classes=len(labels))
    write_confusion_matrix(output_dir / "confusion_matrix.csv", matrix, labels)

    dataset = data.test_loader.dataset
    errors: list[dict[str, Any]] = []
    focused_errors: list[dict[str, Any]] = []
    true_filter = labels.index(args.true_label)
    pred_filter = labels.index(args.pred_label)

    for index, (true_label, pred_label, confidence) in enumerate(
        zip(y_true, y_pred, confidences)
    ):
        if true_label == pred_label:
            continue

        row = {
            "index": index,
            "true_label": labels[true_label],
            "pred_label": labels[pred_label],
            "confidence": f"{confidence:.6f}",
            "text": dataset.texts[index],
        }
        errors.append(row)

        if true_label == true_filter and pred_label == pred_filter:
            focused_errors.append(row)

    focused_name = (
        f"{args.true_label.replace('/', '_')}_to_"
        f"{args.pred_label.replace('/', '_')}.csv"
    )
    write_errors(output_dir / "errors.csv", errors)
    write_errors(output_dir / focused_name, focused_errors)

    print(f"Confusion matrix: {output_dir / 'confusion_matrix.csv'}")
    print(f"All errors: {output_dir / 'errors.csv'}")
    print(f"Focused errors: {output_dir / focused_name}")
    print()
    print("Confusion matrix counts:")
    header = "true\\pred"
    print(f"{header:>12} " + " ".join(f"{label:>10}" for label in labels))
    for label, row in zip(labels, matrix):
        print(f"{label:>12} " + " ".join(f"{value:>10d}" for value in row))
    print()
    print(
        f"{args.true_label} -> {args.pred_label}: "
        f"{len(focused_errors)} / {sum(matrix[true_filter])}"
    )


if __name__ == "__main__":
    main()
