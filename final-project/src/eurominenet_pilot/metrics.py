"""Masked binary segmentation metrics and validation-only threshold selection."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from torch import Tensor


@dataclass(frozen=True)
class BinaryMetrics:
    threshold: float
    true_positive: int
    false_positive: int
    false_negative: int
    true_negative: int
    precision: float
    recall: float
    f1: float
    iou: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def binary_metrics(probability: Tensor, target: Tensor, valid: Tensor, threshold: float) -> BinaryMetrics:
    if probability.shape != target.shape or probability.shape != valid.shape:
        raise ValueError("probability, target, and valid must have identical shapes")
    prediction = probability >= threshold
    truth = target.bool()
    keep = valid.bool()
    true_positive = int((prediction & truth & keep).sum())
    false_positive = int((prediction & ~truth & keep).sum())
    false_negative = int((~prediction & truth & keep).sum())
    true_negative = int((~prediction & ~truth & keep).sum())
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    iou = true_positive / max(true_positive + false_positive + false_negative, 1)
    return BinaryMetrics(
        threshold=threshold,
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
        true_negative=true_negative,
        precision=precision,
        recall=recall,
        f1=f1,
        iou=iou,
    )


def select_validation_threshold(
    probability: Tensor,
    target: Tensor,
    valid: Tensor,
    thresholds: list[float],
) -> tuple[BinaryMetrics, list[BinaryMetrics]]:
    if not thresholds:
        raise ValueError("at least one threshold is required")
    results = [binary_metrics(probability, target, valid, threshold) for threshold in thresholds]
    best = max(results, key=lambda result: (result.f1, -abs(result.threshold - 0.5)))
    return best, results
