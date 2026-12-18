"""Freeze the matched comparison and evaluate both models on complete scenes."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import rasterio
import torch
from rasterio.transform import Affine
from sklearn.metrics import average_precision_score

from .cache import sha256_file
from .metrics import binary_metrics
from .models import build_model
from .reconstruction import (
    DensePrediction,
    Scene,
    load_normalization,
    load_scene,
    predict_scene,
)
from .splits import generate_pairs

MODELS = ("early_fusion", "siamese")
MINIMUM_F1_GAIN = 0.03
ERROR_CLASSES = {
    0: ("true negative", (38, 44, 51, 255)),
    1: ("true positive", (0, 184, 164, 255)),
    2: ("false positive", (235, 170, 50, 255)),
    3: ("false negative", (209, 91, 143, 255)),
    255: ("invalid", (227, 231, 234, 255)),
}
ATTRIBUTION = (
    "Derived from EuroMineNet, Yu et al. (2026), https://doi.org/10.14278/rodare.4656, "
    "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). "
    "Changes: thresholded pilot-model predictions compared with derived addition labels."
)
SUMMARY_METRICS = (
    "precision",
    "recall",
    "f1",
    "iou",
    "average_precision",
    "stable_ground_false_positive_area_m2",
    "absolute_area_error_m2",
    "absolute_percentage_area_error",
    "forward_ms_per_patch_pair",
)


def read_run_record(
    run_dir: Path, training_config: dict[str, Any], normalization_sha256: str
) -> dict[str, Any]:
    receipt_path = run_dir / "run.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("smoke_run") is not False or receipt.get("test_split_accessed") is not False:
        raise ValueError(f"expected a completed, non-smoke development run in {run_dir}")
    if receipt.get("training_config") != training_config:
        raise ValueError(f"training configuration differs for {run_dir}")
    if receipt.get("normalization_sha256") != normalization_sha256:
        raise ValueError(f"normalization checksum differs for {run_dir}")
    if not 0 <= receipt["best_epoch"] < receipt["completed_epochs"]:
        raise ValueError(f"invalid best epoch in {run_dir}")

    validation = receipt["selected_validation_threshold"]
    threshold = float(validation["threshold"])
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError(f"invalid validation threshold in {run_dir}")
    checkpoint_path = run_dir / "best-validation-loss.pt"
    checkpoint_sha256 = sha256_file(checkpoint_path)
    if checkpoint_sha256 != receipt["checkpoint_sha256"]:
        raise ValueError(f"best checkpoint checksum differs for {run_dir}")
    return {
        "model": receipt["model"],
        "seed": receipt["seed"],
        "best_epoch": receipt["best_epoch"],
        "best_validation_loss": receipt["best_validation_loss"],
        "validation_threshold": threshold,
        "checkpoint_sha256": checkpoint_sha256,
        "run_receipt_sha256": sha256_file(receipt_path),
    }


def _matched_seeds(runs: list[dict[str, Any]], config: dict[str, Any]) -> list[int]:
    models = set(config["models"])
    identities = {(run["model"], run["seed"]) for run in runs}
    seeds = sorted({seed for _, seed in identities})
    if (
        not seeds
        or not set(seeds) <= set(config["seeds"])
        or not models
        or not models <= set(MODELS)
        or identities != {(model, seed) for model in models for seed in seeds}
        or len(identities) != len(runs)
    ):
        raise ValueError("supply one completed run per model for each matched, predeclared seed")
    return seeds


def load_frozen_model(run_dir: Path, run: dict[str, Any]) -> torch.nn.Module:
    checkpoint_path = run_dir / "best-validation-loss.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (
        checkpoint["model_name"] != run["model"]
        or checkpoint["seed"] != run["seed"]
        or checkpoint["epoch"] != run["best_epoch"]
        or checkpoint["validation_loss"] != run["best_validation_loss"]
        or checkpoint["smoke_run"] is not False
    ):
        raise ValueError(f"checkpoint metadata differs from the frozen run: {checkpoint_path}")
    bands = checkpoint.get("input_channels_per_date", 10)
    model_options = {"bands": bands} if bands != 10 else {}
    model = build_model(run["model"], pretrained=False, **model_options)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def freeze_evaluation(
    prepared_root: Path,
    run_dirs: list[Path],
    manifest: Path,
    training_config: dict[str, Any],
    site_config: dict[str, Any],
) -> dict[str, Any]:
    """Record the comparison inputs without reading any scene imagery or labels."""
    if (
        training_config.get("input_bands", site_config["imagery"]["bands"])
        != site_config["imagery"]["bands"]
    ):
        raise ValueError("training input bands differ from the site configuration")
    normalization = prepared_root / "normalization.json"
    load_normalization(normalization, len(site_config["imagery"]["bands"]))
    digest = sha256_file(normalization)
    runs = []
    for run_dir in run_dirs:
        run = read_run_record(run_dir, training_config, digest)
        run["run_dir"] = os.path.relpath(run_dir.resolve(), manifest.parent.resolve())
        runs.append(run)
    seeds = _matched_seeds(runs, training_config)
    frozen = {
        "version": 1,
        "training_config": training_config,
        "site_config": site_config,
        "normalization_sha256": digest,
        "matched_seeds": seeds,
        "runs": sorted(runs, key=lambda run: (run["model"], run["seed"])),
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", encoding="utf-8") as stream:
        json.dump(frozen, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return frozen


def _scene_scores(
    scene: Scene, prediction: DensePrediction, threshold: float, pixel_area: float
) -> tuple[dict[str, Any], np.ndarray]:
    if not scene.valid.any():
        raise ValueError("image pair has no jointly valid pixels")
    probability = prediction.probability
    scores = binary_metrics(
        torch.from_numpy(probability),
        torch.from_numpy(scene.target),
        torch.from_numpy(scene.valid),
        threshold,
    ).to_dict()
    actual_area = (scores["true_positive"] + scores["false_negative"]) * pixel_area
    predicted_area = (scores["true_positive"] + scores["false_positive"]) * pixel_area
    area_error = abs(predicted_area - actual_area)
    errors = np.full(scene.valid.shape, 255, dtype=np.uint8)
    truth = scene.target[scene.valid].astype(bool)
    predicted = probability[scene.valid] >= threshold
    errors[scene.valid] = np.where(predicted, np.where(truth, 1, 2), np.where(truth, 3, 0))
    return {
        **scores,
        "valid_pixels": int(scene.valid.sum()),
        "valid_mask_sha256": hashlib.sha256(scene.valid.tobytes()).hexdigest(),
        "stable_ground_false_positive_area_m2": (
            int(np.count_nonzero((errors == 2) & scene.stable)) * pixel_area
            if scene.stable is not None
            else None
        ),
        "average_precision": (
            float(average_precision_score(truth, probability[scene.valid])) if truth.any() else None
        ),
        "reference_area_m2": actual_area,
        "predicted_area_m2": predicted_area,
        "absolute_area_error_m2": area_error,
        "absolute_percentage_area_error": 100 * area_error / actual_area if actual_area else None,
        "patch_pairs": prediction.windows,
        "forward_ms_per_patch_pair": 1000 * prediction.elapsed_seconds / prediction.windows,
        "peak_gpu_memory_bytes": prediction.peak_gpu_memory_bytes,
    }, errors


def _write_error_map(path: Path, errors: np.ndarray, scene: Scene, tags: dict[str, str]) -> None:
    spec = scene.raster
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=spec.width,
        height=spec.height,
        count=1,
        dtype="uint8",
        crs=spec.crs,
        transform=Affine(*spec.transform[:6]),
        nodata=255,
        compress="deflate",
    ) as raster:
        raster.write(errors, 1)
        raster.write_colormap(1, {code: color for code, (_, color) in ERROR_CLASSES.items()})
        raster.update_tags(
            **tags,
            attribution=ATTRIBUTION,
            legend=json.dumps({code: label for code, (label, _) in ERROR_CLASSES.items()}),
        )


def _average(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    averages: dict[str, float | None] = {}
    for metric in SUMMARY_METRICS:
        defined = [row[metric] for row in rows if row.get(metric) is not None]
        averages[metric] = mean(defined) if defined else None
    return averages


def _summarize(results: list[dict[str, Any]], seeds: list[int], split: str) -> dict[str, Any]:
    models = {}
    for name in sorted({run["model"] for run in results}):
        per_seed = [run for run in results if run["model"] == name]
        pair_keys = [(row["year_a"], row["year_b"]) for row in per_seed[0]["pairs"]]
        macro = _average([run["macro"] for run in per_seed])
        models[name] = {
            "macro": macro,
            "pairs": [
                {
                    "year_a": year_a,
                    "year_b": year_b,
                    **_average([run["pairs"][index] for run in per_seed]),
                }
                for index, (year_a, year_b) in enumerate(pair_keys)
            ],
            "peak_gpu_memory_bytes": max(
                (
                    run["peak_gpu_memory_bytes"]
                    for run in per_seed
                    if run["peak_gpu_memory_bytes"] is not None
                ),
                default=None,
            ),
        }
    if set(models) != set(MODELS):
        return {"matched_seeds": seeds, "models": models}
    gain = models["siamese"]["macro"]["f1"] - models["early_fusion"]["macro"]["f1"]
    return {
        "matched_seeds": seeds,
        "models": models,
        "siamese_minus_early_fusion_macro_f1": gain,
        "proposal_minimum_f1_gain": MINIMUM_F1_GAIN,
        "supports_siamese": (
            gain >= MINIMUM_F1_GAIN or math.isclose(gain, MINIMUM_F1_GAIN, rel_tol=0, abs_tol=1e-12)
        )
        if split == "test"
        else None,
    }


def evaluate(
    site_root: Path,
    prepared_root: Path,
    manifest: Path,
    output_root: Path,
    *,
    split: str = "validation",
    allow_test: bool = False,
) -> dict[str, Any]:
    """Evaluate the exact frozen model/seed cohort using the same dense path."""
    if split not in {"validation", "test"}:
        raise ValueError(f"unsupported evaluation split: {split}")
    if split == "test" and not allow_test:
        raise PermissionError("held-out evaluation requires --allow-test and a frozen manifest")
    if output_root.exists():
        raise FileExistsError(f"evaluation output already exists: {output_root}")

    frozen = json.loads(manifest.read_text(encoding="utf-8"))
    if frozen.get("version") != 1:
        raise ValueError("unsupported evaluation manifest version")
    training_config = frozen["training_config"]
    site_config = frozen["site_config"]
    runs = frozen["runs"]
    seeds = _matched_seeds(runs, training_config)
    if seeds != frozen["matched_seeds"]:
        raise ValueError("frozen matched seeds differ from the run list")
    normalization = prepared_root / "normalization.json"
    digest = sha256_file(normalization)
    if digest != frozen["normalization_sha256"]:
        raise ValueError("current normalization differs from the frozen manifest")
    band_mean, band_std = load_normalization(normalization, len(site_config["imagery"]["bands"]))
    for run in runs:
        run_dir = manifest.parent / run["run_dir"]
        actual = read_run_record(run_dir, training_config, digest)
        if actual != {key: value for key, value in run.items() if key != "run_dir"}:
            raise ValueError(f"run receipt differs from the frozen manifest: {run_dir}")

    pairs = [pair for pair in generate_pairs() if pair.split == split]
    patch_config = site_config["patches"]
    pixel_area = float(site_config["imagery"]["pixel_size_metres"]) ** 2
    options = training_config["optimization"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    results = []
    with TemporaryDirectory(prefix=".evaluation-", dir=output_root.parent) as temporary:
        staged = Path(temporary) / "result"
        for run in runs:
            model_name, seed = run["model"], run["seed"]
            model = load_frozen_model(manifest.parent / run["run_dir"], run).to(device)
            rows = []
            map_directory = staged / f"{model_name}-seed-{seed}"
            map_directory.mkdir(parents=True)
            for pair in pairs:
                scene = load_scene(site_root, pair, band_mean, band_std, allow_test=allow_test)
                prediction = predict_scene(
                    model,
                    scene,
                    patch_size=patch_config["size"],
                    stride=patch_config["stride"],
                    batch_size=options["batch_size"],
                    device=device,
                    mixed_precision=options["mixed_precision"],
                )
                scores, errors = _scene_scores(
                    scene, prediction, run["validation_threshold"], pixel_area
                )
                map_path = map_directory / f"{pair.year_a}_{pair.year_b}_errors.tif"
                _write_error_map(
                    map_path,
                    errors,
                    scene,
                    {
                        "model": model_name,
                        "seed": str(seed),
                        "split": split,
                        "earlier_year": str(pair.year_a),
                        "later_year": str(pair.year_b),
                        "threshold": str(run["validation_threshold"]),
                    },
                )
                rows.append(
                    {
                        "year_a": pair.year_a,
                        "year_b": pair.year_b,
                        "error_map": map_path.relative_to(staged).as_posix(),
                        **scores,
                    }
                )
            results.append(
                {
                    "model": model_name,
                    "seed": seed,
                    "pairs": rows,
                    "macro": _average(rows),
                    "peak_gpu_memory_bytes": max(
                        (
                            row["peak_gpu_memory_bytes"]
                            for row in rows
                            if row["peak_gpu_memory_bytes"] is not None
                        ),
                        default=None,
                    ),
                }
            )
            del model
        report = {
            "split": split,
            "test_split_accessed": split == "test",
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
            "evaluation_manifest_sha256": sha256_file(manifest),
            "pixel_area_m2": pixel_area,
            "patch_size": patch_config["size"],
            "patch_stride": patch_config["stride"],
            "batch_size": options["batch_size"],
            "mixed_precision": device.type == "cuda" and options["mixed_precision"],
            "attribution": ATTRIBUTION,
            "runs": results,
            **_summarize(results, seeds, split),
        }
        (staged / "evaluation.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        staged.rename(output_root)
    return report
