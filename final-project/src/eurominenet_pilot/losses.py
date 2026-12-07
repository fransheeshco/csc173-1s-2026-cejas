"""Training-only class weighting and masked BCE-Dice loss."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class BCEDiceLoss(nn.Module):
    def __init__(
        self,
        pos_weight: float,
        *,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        if pos_weight <= 0:
            raise ValueError("pos_weight must be positive")
        if bce_weight < 0 or dice_weight < 0 or bce_weight + dice_weight == 0:
            raise ValueError("loss weights must be nonnegative and not both zero")
        self.register_buffer("pos_weight", torch.tensor(float(pos_weight)))
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, logits: Tensor, target: Tensor, valid: Tensor) -> Tensor:
        if logits.shape != target.shape or logits.shape != valid.shape:
            raise ValueError("logits, target, and valid must have identical shapes")
        valid_float = valid.float()
        denominator = valid_float.sum().clamp_min(1.0)
        bce = F.binary_cross_entropy_with_logits(
            logits,
            target,
            pos_weight=self.pos_weight,
            reduction="none",
        )
        bce = (bce * valid_float).sum() / denominator

        probabilities = torch.sigmoid(logits) * valid_float
        masked_target = target * valid_float
        spatial_dims = tuple(range(1, logits.ndim))
        intersection = (probabilities * masked_target).sum(dim=spatial_dims)
        total = probabilities.sum(dim=spatial_dims) + masked_target.sum(dim=spatial_dims)
        dice_loss = 1.0 - ((2.0 * intersection + self.smooth) / (total + self.smooth)).mean()
        return self.bce_weight * bce + self.dice_weight * dice_loss


def calculate_training_pos_weight(dataset: object) -> float:
    """Calculate negative/positive valid pixels from a training dataset only."""
    if getattr(dataset, "split", None) != "train":
        raise ValueError("class weights must be calculated from the training split only")
    positives = 0
    negatives = 0
    for index in range(len(dataset)):  # type: ignore[arg-type]
        sample = dataset[index]  # type: ignore[index]
        target = sample["target"].bool()
        valid = sample["valid"].bool()
        positives += int((target & valid).sum())
        negatives += int((~target & valid).sum())
    if positives == 0:
        raise ValueError("training split contains no positive pixels")
    return negatives / positives
