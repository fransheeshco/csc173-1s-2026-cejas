"""Leakage-safe training and validation threshold selection for the pilot models."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from .dataset import PatchDataset
from .losses import BCEDiceLoss, calculate_training_pos_weight
from .metrics import select_validation_threshold
from .models import build_model, trainable_parameter_count


@dataclass(frozen=True)
class TrainingSettings:
    learning_rate: float
    weight_decay: float
    batch_size: int
    gradient_accumulation_steps: int
    maximum_epochs: int
    early_stopping_patience: int
    mixed_precision: bool


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _settings(config: dict[str, Any]) -> TrainingSettings:
    optimization = config["optimization"]
    return TrainingSettings(
        learning_rate=float(optimization["learning_rate"]),
        weight_decay=float(optimization["weight_decay"]),
        batch_size=int(optimization["batch_size"]),
        gradient_accumulation_steps=int(optimization["gradient_accumulation_steps"]),
        maximum_epochs=int(optimization["maximum_epochs"]),
        early_stopping_patience=int(optimization["early_stopping_patience"]),
        mixed_precision=bool(optimization["mixed_precision"]),
    )


def _move_batch(batch: dict[str, Any], device: torch.device) -> tuple[Tensor, ...]:
    return (
        batch["image_a"].to(device, non_blocking=True),
        batch["image_b"].to(device, non_blocking=True),
        batch["target"].to(device, non_blocking=True),
        batch["valid"].to(device, non_blocking=True),
    )


def _train_epoch(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    criterion: BCEDiceLoss,
    optimizer: AdamW,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    accumulation_steps: int,
    amp_enabled: bool,
    maximum_batches: int | None,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    batches = 0
    for batch_index, batch in enumerate(loader):
        if maximum_batches is not None and batch_index >= maximum_batches:
            break
        image_a, image_b, target, valid = _move_batch(batch, device)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            loss = criterion(model(image_a, image_b), target, valid)
            scaled_loss = loss / accumulation_steps
        scaler.scale(scaled_loss).backward()
        should_step = (batch_index + 1) % accumulation_steps == 0
        if should_step:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        total_loss += float(loss.detach())
        batches += 1
    if batches and batches % accumulation_steps:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    return total_loss / max(batches, 1)


@torch.no_grad()
def _validate(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    criterion: BCEDiceLoss,
    device: torch.device,
    amp_enabled: bool,
    maximum_batches: int | None,
) -> tuple[float, Tensor, Tensor, Tensor]:
    model.eval()
    total_loss = 0.0
    probabilities: list[Tensor] = []
    targets: list[Tensor] = []
    valid_masks: list[Tensor] = []
    batches = 0
    for batch_index, batch in enumerate(loader):
        if maximum_batches is not None and batch_index >= maximum_batches:
            break
        image_a, image_b, target, valid = _move_batch(batch, device)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(image_a, image_b)
            loss = criterion(logits, target, valid)
        total_loss += float(loss)
        batches += 1
        probabilities.append(torch.sigmoid(logits).cpu())
        targets.append(target.cpu())
        valid_masks.append(valid.cpu())
    if not probabilities:
        raise ValueError("validation loader produced no batches")
    return (
        total_loss / batches,
        torch.cat(probabilities),
        torch.cat(targets),
        torch.cat(valid_masks),
    )


def run_training(
    prepared_root: Path,
    output_root: Path,
    model_name: str,
    seed: int,
    config: dict[str, Any],
    *,
    smoke_batches: int | None = None,
) -> dict[str, Any]:
    """Train without constructing a test dataset, then tune threshold on validation only."""
    if model_name not in config["models"]:
        raise ValueError(f"model {model_name!r} is not enabled by the training config")
    if seed not in config["seeds"]:
        raise ValueError(f"seed {seed} is not predeclared in the training config")
    if smoke_batches is not None and smoke_batches < 1:
        raise ValueError("smoke_batches must be positive")

    seed_everything(seed)
    settings = _settings(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = settings.mixed_precision and device.type == "cuda"
    train_dataset = PatchDataset(
        prepared_root, "train", augment=True, augmentation_seed=seed
    )
    validation_dataset = PatchDataset(prepared_root, "validation")
    pos_weight = calculate_training_pos_weight(train_dataset)
    train_loader = DataLoader(
        train_dataset,
        batch_size=settings.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=settings.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )

    model = build_model(model_name, pretrained=bool(config["pretrained_encoder"])).to(device)
    criterion = BCEDiceLoss(
        pos_weight,
        bce_weight=float(config["loss"]["bce_weight"]),
        dice_weight=float(config["loss"]["dice_weight"]),
    ).to(device)
    optimizer = AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    output_root.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_root / "best-validation-loss.pt"
    best_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []
    maximum_epochs = 1 if smoke_batches is not None else settings.maximum_epochs
    started = time.perf_counter()
    for epoch in range(maximum_epochs):
        train_dataset.set_epoch(epoch)
        train_loss = _train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            settings.gradient_accumulation_steps,
            amp_enabled,
            smoke_batches,
        )
        validation_loss, _, _, _ = _validate(
            model,
            validation_loader,
            criterion,
            device,
            amp_enabled,
            smoke_batches,
        )
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss}
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_name": model_name,
                    "seed": seed,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_loss": validation_loss,
                    "pos_weight": pos_weight,
                    "training_settings": asdict(settings),
                    "smoke_run": smoke_batches is not None,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= settings.early_stopping_patience:
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    validation_loss, probability, target, valid = _validate(
        model,
        validation_loader,
        criterion,
        device,
        amp_enabled,
        smoke_batches,
    )
    threshold_config = config["threshold_selection"]
    thresholds = np.arange(
        threshold_config["minimum"],
        threshold_config["maximum"] + threshold_config["step"] / 2,
        threshold_config["step"],
    ).round(10).tolist()
    best_metrics, threshold_results = select_validation_threshold(
        probability, target, valid, thresholds
    )
    result = {
        "model": model_name,
        "seed": seed,
        "device": str(device),
        "trainable_parameters": trainable_parameter_count(model),
        "training_settings": asdict(settings),
        "positive_class_weight": pos_weight,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "reloaded_validation_loss": validation_loss,
        "selected_validation_threshold": best_metrics.to_dict(),
        "threshold_sweep": [metrics.to_dict() for metrics in threshold_results],
        "history": history,
        "elapsed_seconds": time.perf_counter() - started,
        "smoke_run": smoke_batches is not None,
        "test_split_accessed": False,
        "checkpoint": str(checkpoint_path),
    }
    (output_root / "run.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
