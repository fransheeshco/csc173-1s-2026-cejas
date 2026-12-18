"""Leakage-safe training and validation threshold selection for the pilot models."""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from .cache import sha256_file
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


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _atomic_json_write(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _validate_resume_checkpoint(
    checkpoint: dict[str, Any],
    model_name: str,
    seed: int,
    config: dict[str, Any],
    smoke_batches: int | None,
) -> None:
    expected = {
        "model_name": model_name,
        "seed": seed,
        "config": config,
        "smoke_run": smoke_batches is not None,
    }
    actual = {key: checkpoint.get(key) for key in expected}
    if actual != expected:
        raise ValueError("resume checkpoint does not match the requested experiment")


def run_training(
    prepared_root: Path,
    output_root: Path,
    model_name: str,
    seed: int,
    config: dict[str, Any],
    *,
    smoke_batches: int | None = None,
    resume: bool = False,
    epoch_callback: Callable[[dict[str, float | int]], None] | None = None,
) -> dict[str, Any]:
    """Train without constructing a test dataset, then tune threshold on validation only."""
    if model_name not in config["models"]:
        raise ValueError(f"model {model_name!r} is not enabled by the training config")
    if seed not in config["seeds"]:
        raise ValueError(f"seed {seed} is not predeclared in the training config")
    if smoke_batches is not None and smoke_batches < 1:
        raise ValueError("smoke_batches must be positive")

    output_root.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_root / "best-validation-loss.pt"
    pending_best_path = output_root / ".pending-best.pt"
    latest_path = output_root / "latest-training-state.pt"
    result_path = output_root / "run.json"
    if resume and result_path.is_file():
        completed = json.loads(result_path.read_text(encoding="utf-8"))
        if completed.get("model") != model_name or completed.get("seed") != seed:
            raise ValueError("completed run does not match the requested experiment")
        if (
            completed.get("training_config") != config
            or completed.get("smoke_run") != (smoke_batches is not None)
        ):
            raise ValueError("completed run settings differ from the requested experiment")
        completed["already_complete"] = True
        return completed
    if not resume and any(path.exists() for path in (checkpoint_path, latest_path, result_path)):
        raise FileExistsError(
            f"training artifacts already exist under {output_root}; use resume=True"
        )

    normalization_path = prepared_root / "normalization.json"
    normalization_sha256 = (
        sha256_file(normalization_path) if normalization_path.is_file() else None
    )
    seed_everything(seed)
    settings = _settings(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = settings.mixed_precision and device.type == "cuda"
    band_indices = config.get("input_band_indices")
    train_dataset = PatchDataset(
        prepared_root, "train", augment=True, augmentation_seed=seed, band_indices=band_indices
    )
    validation_dataset = PatchDataset(prepared_root, "validation", band_indices=band_indices)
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

    bands = len(config["input_bands"]) if "input_bands" in config else 10
    if train_dataset[0]["image_a"].shape[0] != bands:
        raise ValueError("prepared patch channels differ from the training configuration")
    model = build_model(model_name, pretrained=bool(config["pretrained_encoder"]), bands=bands).to(
        device
    )
    criterion = BCEDiceLoss(
        pos_weight,
        bce_weight=float(config["loss"]["bce_weight"]),
        dice_weight=float(config["loss"]["dice_weight"]),
    ).to(device)
    optimizer = AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    best_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []
    start_epoch = 0
    previous_elapsed_seconds = 0.0
    if resume:
        if not latest_path.is_file():
            raise FileNotFoundError(f"resume state does not exist: {latest_path}")
        # The CPU and CUDA RNG APIs both restore state from CPU byte tensors.
        # Model and optimizer loaders copy their states to the parameter devices.
        latest = torch.load(latest_path, map_location="cpu", weights_only=False)
        _validate_resume_checkpoint(latest, model_name, seed, config, smoke_batches)
        if latest.get("normalization_sha256", normalization_sha256) != normalization_sha256:
            raise ValueError("training normalization differs from the latest checkpoint")
        model.load_state_dict(latest["model_state_dict"])
        optimizer.load_state_dict(latest["optimizer_state_dict"])
        scaler.load_state_dict(latest["scaler_state_dict"])
        best_loss = float(latest["best_validation_loss"])
        best_epoch = int(latest["best_epoch"])
        epochs_without_improvement = int(latest["epochs_without_improvement"])
        history = list(latest["history"])
        start_epoch = int(latest["next_epoch"])
        previous_elapsed_seconds = float(latest["elapsed_seconds"])
        _restore_rng_state(latest["rng_state"])
        if pending_best_path.is_file():
            pending = torch.load(pending_best_path, map_location="cpu", weights_only=True)
            if pending["epoch"] == best_epoch and pending["validation_loss"] == best_loss:
                pending_best_path.replace(checkpoint_path)
            else:
                pending_best_path.unlink()

    maximum_epochs = 1 if smoke_batches is not None else settings.maximum_epochs
    started = time.perf_counter()
    for epoch in range(start_epoch, maximum_epochs):
        if epochs_without_improvement >= settings.early_stopping_patience:
            break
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
        improved = validation_loss < best_loss
        if improved:
            best_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            _atomic_torch_save(
                {
                    "model_name": model_name,
                    "input_channels_per_date": bands,
                    "seed": seed,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "validation_loss": validation_loss,
                    "pos_weight": pos_weight,
                    "training_settings": asdict(settings),
                    "smoke_run": smoke_batches is not None,
                },
                pending_best_path,
            )
        else:
            epochs_without_improvement += 1

        elapsed_seconds = previous_elapsed_seconds + time.perf_counter() - started
        _atomic_torch_save(
            {
                "model_name": model_name,
                "seed": seed,
                "config": config,
                "smoke_run": smoke_batches is not None,
                "next_epoch": epoch + 1,
                "normalization_sha256": normalization_sha256,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_validation_loss": best_loss,
                "best_epoch": best_epoch,
                "epochs_without_improvement": epochs_without_improvement,
                "history": history,
                "elapsed_seconds": elapsed_seconds,
                "rng_state": _rng_state(),
            },
            latest_path,
        )
        if improved:
            pending_best_path.replace(checkpoint_path)
        if epoch_callback is not None:
            epoch_callback(history[-1])

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"best checkpoint does not exist: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (checkpoint["epoch"], checkpoint["validation_loss"]) != (best_epoch, best_loss):
        raise ValueError("best checkpoint does not match the committed epoch state")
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
    elapsed_seconds = previous_elapsed_seconds + time.perf_counter() - started
    result: dict[str, Any] = {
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
        "training_config": config,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "normalization_sha256": normalization_sha256,
        "threshold_sweep": [metrics.to_dict() for metrics in threshold_results],
        "history": history,
        "elapsed_seconds": elapsed_seconds,
        "completed_epochs": len(history),
        "resumed_from_epoch": start_epoch if resume else None,
        "smoke_run": smoke_batches is not None,
        "test_split_accessed": False,
        "checkpoint": str(checkpoint_path),
        "latest_training_state": str(latest_path),
    }
    _atomic_json_write(result, result_path)
    return result
