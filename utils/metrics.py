"""Classification metrics without external runtime dependencies."""

from __future__ import annotations

from typing import Sequence


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _format_report(
    per_class: list[dict[str, float]],
    accuracy: float,
    macro_f1: float,
    target_names: Sequence[str],
    total: int,
) -> str:
    lines = [
        f"{'':>12} {'precision':>10} {'recall':>10} {'f1-score':>10} {'support':>10}",
        "",
    ]
    for name, metrics in zip(target_names, per_class):
        lines.append(
            f"{name:>12} "
            f"{metrics['precision']:>10.4f} "
            f"{metrics['recall']:>10.4f} "
            f"{metrics['f1']:>10.4f} "
            f"{int(metrics['support']):>10d}"
        )

    lines.extend(
        [
            "",
            f"{'accuracy':>12} {'':>10} {'':>10} {accuracy:>10.4f} {total:>10d}",
            f"{'macro avg':>12} {'':>10} {'':>10} {macro_f1:>10.4f} {total:>10d}",
        ]
    )
    return "\n".join(lines)


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    target_names: Sequence[str],
) -> dict[str, object]:
    num_classes = len(target_names)
    total = len(y_true)
    correct = sum(int(true == pred) for true, pred in zip(y_true, y_pred))
    accuracy = _safe_divide(correct, total)

    per_class: list[dict[str, float]] = []
    f1_scores: list[float] = []
    for class_id in range(num_classes):
        tp = sum(
            int(true == class_id and pred == class_id)
            for true, pred in zip(y_true, y_pred)
        )
        fp = sum(
            int(true != class_id and pred == class_id)
            for true, pred in zip(y_true, y_pred)
        )
        fn = sum(
            int(true == class_id and pred != class_id)
            for true, pred in zip(y_true, y_pred)
        )
        support = sum(int(true == class_id) for true in y_true)

        precision = _safe_divide(tp, tp + fp)
        recall = _safe_divide(tp, tp + fn)
        f1 = _safe_divide(2 * precision * recall, precision + recall)
        f1_scores.append(f1)
        per_class.append(
            {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": float(support),
            }
        )

    macro_f1 = _safe_divide(sum(f1_scores), num_classes)
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "report": _format_report(
            per_class=per_class,
            accuracy=accuracy,
            macro_f1=macro_f1,
            target_names=target_names,
            total=total,
        ),
    }
