"""Prepare, train, and score a matched benchmark on one frozen mine split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
import torch

from .cache import sha256_file
from .evaluation import load_frozen_model, read_run_record
from .input_comparison import INPUTS, RADAR_BAND, TEXTURE_BAND, glcm_contrast
from .io import annual_paths, read_image, read_label
from .metrics import binary_metrics
from .models import SENTINEL2_BANDS
from .prepare import _stable_rank
from .reconstruction import Scene, normalize_image, predict_scene
from .stats import RunningBandStats
from .targets import expansion_mask
from .tiling import generate_windows
from .training import run_training

FULL_BANDS = (*SENTINEL2_BANDS, TEXTURE_BAND, RADAR_BAND)
PATCHES_PER_PAIR = 32


def _entries(plan, split):
    for mine in plan["sites"][split]:
        yield mine, plan["coverage"][mine]["pairs"]


def _features(data, mine, year, bounds):
    site = data / mine
    image, valid, spec = read_image(annual_paths(site, year)[0])
    texture = glcm_contrast(image[SENTINEL2_BANDS.index("B11")], valid, *bounds)
    with rasterio.open(site / "radar" / f"Year{year}.tif") as src:
        if src.shape != valid.shape or str(src.crs) != spec.crs or tuple(src.transform) != spec.transform:
            raise ValueError(f"Radar grid changed: {mine}, {year}")
        radar = src.read(1)
    common = valid & np.isfinite(texture) & np.isfinite(radar)
    return np.concatenate((image, texture[None], radar[None]), axis=0), common, spec


def _normalization(data, plan, digest):
    samples = []
    for mine in plan["sites"]["train"]:
        for year in plan["years"]:
            image, valid, _ = read_image(annual_paths(data / mine, year)[0])
            swir = image[SENTINEL2_BANDS.index("B11"), valid]
            samples.append(swir[np.linspace(0, len(swir) - 1, min(len(swir), 4096), dtype=int)])
    bounds = np.percentile(np.concatenate(samples), [2, 98]).tolist()
    stats = RunningBandStats.empty(len(FULL_BANDS))
    for mine in plan["sites"]["train"]:
        for year in plan["years"]:
            image, valid, _ = _features(data, mine, year, bounds)
            stats.update(image, valid)
    if not np.isfinite(stats.std).all() or np.any(stats.std <= 0):
        raise ValueError("Training normalization has an invalid band variance.")
    return {
        "split_sha256": digest,
        "source_sites": plan["sites"]["train"],
        "source_years": plan["years"],
        "bands": list(FULL_BANDS),
        "valid_pixel_count": stats.count,
        "glcm_bounds": bounds,
        "mean": stats.mean.tolist(),
        "std": stats.std.tolist(),
    }


def _scene(data, mine, pair, stats):
    year_a, year_b = pair["earlier"], pair["later"]
    a, valid_a, spec_a = _features(data, mine, year_a, stats["glcm_bounds"])
    b, valid_b, spec_b = _features(data, mine, year_b, stats["glcm_bounds"])
    if spec_a != spec_b:
        raise ValueError(f"Optical grids differ for {mine}: {year_a}–{year_b}")
    valid = valid_a & valid_b
    if hashlib.sha256(valid.tobytes()).hexdigest() != pair["valid_mask_sha256"]:
        raise ValueError(f"The shared validity mask changed for {mine}: {year_a}–{year_b}")
    mask_a, _ = read_label(annual_paths(data / mine, year_a)[1])
    mask_b, _ = read_label(annual_paths(data / mine, year_b)[1])
    center = np.asarray(stats["mean"])[:, None, None]
    scale = np.asarray(stats["std"])[:, None, None]
    return Scene(
        normalize_image(a, valid_a, center, scale), normalize_image(b, valid_b, center, scale),
        expansion_mask(mask_a, mask_b), valid, spec_a, (mask_a != 0) == (mask_b != 0),
    )


def prepare(root, plan, digest):
    data = root / "data"
    prepared = root / "prepared"
    if prepared.exists():
        _verify_prepared(prepared, plan, digest)
        return
    stats = _normalization(data, plan, digest)
    with TemporaryDirectory(prefix=".prepare-", dir=root) as temp:
        stage = Path(temp) / "prepared"
        stage.mkdir()
        (stage / "normalization.json").write_text(json.dumps(stats, indent=2) + "\n")
        rows = []
        for split in ("train", "validation"):
            for mine, pairs in _entries(plan, split):
                for pair in pairs:
                    scene = _scene(data, mine, pair, stats)
                    candidates = []
                    for window in generate_windows(
                        *scene.valid.shape, plan["patch_size"], plan["stride"]
                    ):
                        rs = slice(window.row, window.row + window.height)
                        cs = slice(window.col, window.col + window.width)
                        valid = scene.valid[rs, cs]
                        if valid.mean() < plan["minimum_valid_patch_fraction"]:
                            continue
                        patch_id = (
                            f"{mine}_{pair['earlier']}_{pair['later']}"
                            f"_r{window.row:05d}_c{window.col:05d}"
                        )
                        candidates.append((patch_id, rs, cs, bool(np.any(scene.target[rs, cs] & valid))))
                    if not candidates:
                        raise ValueError(f"No eligible windows for {mine}, {pair['later']}")
                    ordered = sorted(candidates, key=lambda item: _stable_rank(plan["selection_seed"], item[0]))
                    positives = [item for item in ordered if item[3]]
                    negatives = [item for item in ordered if not item[3]]
                    examples = positives[:1] + negatives[:1]
                    selected = (examples + [
                        item for item in ordered if item not in examples
                    ])[:PATCHES_PER_PAIR]
                    for patch_id, rs, cs, _ in selected:
                        patch_path = Path("patches") / split / mine / f"{patch_id}.npz"
                        (stage / patch_path).parent.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(
                            stage / patch_path, image_a=scene.earlier[:, rs, cs],
                            image_b=scene.later[:, rs, cs], target=scene.target[rs, cs],
                            valid=scene.valid[rs, cs],
                        )
                        rows.append({
                            "patch_id": patch_id, "site": mine, "split": split,
                            "year_a": pair["earlier"], "year_b": pair["later"],
                            "path": patch_path.as_posix(),
                        })
                print(f"Prepared {split} patches for {mine}", flush=True)
        with (stage / "patch_manifest.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        stage.rename(prepared)


def _verify_prepared(prepared, plan, digest):
    stats = json.loads((prepared / "normalization.json").read_text())
    if stats["split_sha256"] != digest or stats["source_sites"] != plan["sites"]["train"]:
        raise ValueError("Prepared data belong to a different split.")
    with (prepared / "patch_manifest.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] not in {"train", "validation"} or row["site"] not in plan["sites"][row["split"]]:
                raise ValueError("Prepared patch appears in the wrong mine split.")
    return stats


def _config(base, variant, model, prepared, digest):
    bands = (*SENTINEL2_BANDS, *INPUTS[variant])
    return {
        **base, "models": [model], "input_configuration": variant, "input_bands": list(bands),
        "input_band_indices": [FULL_BANDS.index(band) for band in bands],
        "split_sha256": digest,
        "patch_manifest_sha256": sha256_file(prepared / "patch_manifest.csv"),
    }


def fit(root, plan, digest, base, *, only_seed=None, smoke=False,
        discard_completed_resume=False, epoch_callback=None):
    prepared = root / "prepared"
    _verify_prepared(prepared, plan, digest)
    normalization = sha256_file(prepared / "normalization.json")
    for seed in plan["seeds"]:
        if only_seed is not None and seed != only_seed:
            continue
        for variant in plan["input_configurations"]:
            for model in plan["models"]:
                path = root / ("smoke-runs" if smoke else "runs") / variant / model / f"seed-{seed}"
                config = _config(base, variant, model, prepared, digest)
                resume = any((path / n).is_file() for n in ("run.json", "latest-training-state.pt"))
                print(f"{variant}, {model}, seed {seed}", flush=True)
                result = run_training(prepared, path, model, seed, config, resume=resume,
                                      smoke_batches=1 if smoke else None,
                                      epoch_callback=epoch_callback)
                if not smoke:
                    record = read_run_record(path, config, normalization)
                    if (record["model"], record["seed"]) != (model, seed):
                        raise ValueError(f"Unexpected run identity at {path}")
                    if discard_completed_resume:
                        (path / "latest-training-state.pt").unlink(missing_ok=True)
                print(f"Complete: {model}, {variant}, seed {seed}, "
                      f"{result['completed_epochs']} epochs", flush=True)


def score(root, plan, digest, base, *, results_root=None):
    results_root = root if results_root is None else results_root
    results_root.mkdir(parents=True, exist_ok=True)
    comparison = results_root / "comparison.json"
    if comparison.exists():
        raise FileExistsError(f"Held-out scores already exist: {comparison}")
    prepared = root / "prepared"
    stats = _verify_prepared(prepared, plan, digest)
    normalization = sha256_file(prepared / "normalization.json")
    frozen = {}
    for variant in plan["input_configurations"]:
        for model in plan["models"]:
            config = _config(base, variant, model, prepared, digest)
            for seed in plan["seeds"]:
                path = root / "runs" / variant / model / f"seed-{seed}"
                record = read_run_record(path, config, normalization)
                if (record["model"], record["seed"]) != (model, seed):
                    raise ValueError(f"Unexpected run identity at {path}")
                frozen[variant, model, seed] = path, record, config["input_band_indices"]

    receipt = {
        "split_sha256": digest, "normalization_sha256": normalization,
        "patch_manifest_sha256": sha256_file(prepared / "patch_manifest.csv"),
        "runs": [
            {"variant": key[0], "path": path.relative_to(root).as_posix(), **record}
            for key, (path, record, _) in frozen.items()
        ],
    }
    receipt_path = results_root / "frozen-evaluation.json"
    if receipt_path.exists():
        if json.loads(receipt_path.read_text()) != receipt:
            raise ValueError("Current checkpoints differ from the frozen evaluation cohort.")
    else:
        _save_json(receipt_path, receipt)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    progress = results_root / "score-progress"
    progress.mkdir(exist_ok=True)
    receipt_digest = sha256_file(receipt_path)
    for (variant, model, seed), (path, record, bands) in frozen.items():
        saved = progress / f"{variant}-{model}-seed-{seed}.json"
        if saved.exists():
            cached = json.loads(saved.read_text())
            if (
                cached["frozen_evaluation_sha256"] != receipt_digest
                or [(r["input"], r["model"], r["seed"], r["site"]) for r in cached["rows"]]
                != [(variant, model, seed, mine) for mine in plan["sites"]["test"]]
            ):
                raise ValueError(f"Cached scores do not match the frozen evaluation: {saved}")
            rows.extend(cached["rows"])
            print(f"Restored scores for {variant}, {model}, seed {seed}", flush=True)
            continue
        net = load_frozen_model(path, record).to(device).eval()
        run_rows = []
        for mine, pairs in _entries(plan, "test"):
            totals = np.zeros(6, dtype=np.int64)
            for pair in pairs:
                full = _scene(root / "data", mine, pair, stats)
                scene = Scene(full.earlier[bands], full.later[bands], full.target, full.valid,
                              full.raster, full.stable)
                probability = predict_scene(
                    net, scene, patch_size=plan["patch_size"], stride=plan["stride"],
                    batch_size=base["optimization"]["batch_size"], device=device,
                    mixed_precision=device.type == "cuda" and base["optimization"]["mixed_precision"],
                ).probability
                threshold = record["validation_threshold"]
                result = binary_metrics(torch.from_numpy(probability), torch.from_numpy(scene.target),
                                        torch.from_numpy(scene.valid), threshold)
                stable = scene.valid & scene.stable
                totals += (result.true_positive, result.false_positive, result.false_negative,
                           int((stable & (probability >= threshold)).sum()), int(stable.sum()),
                           int(scene.valid.sum()))
            tp, fp, fn, stable_fp, stable_count, valid_count = map(int, totals)
            run_rows.append({
                "input": variant, "model": model, "seed": seed, "site": mine,
                "f1": 2 * tp / (2 * tp + fp + fn) if tp + fn else None,
                "stable_ground_fp_pct": 100 * stable_fp / stable_count if stable_count else None,
                "valid_pixels": valid_count,
            })
            print(f"Scored {variant}, {model}, seed {seed}, {mine}", flush=True)
        del net
        _save_json(saved, {"frozen_evaluation_sha256": receipt_digest, "rows": run_rows})
        rows.extend(run_rows)
    summary = {}
    for variant in plan["input_configurations"]:
        summary[variant] = {}
        for model in plan["models"]:
            matching = [row for row in rows if row["input"] == variant and row["model"] == model]
            metrics = {}
            for metric in ("f1", "stable_ground_fp_pct"):
                values = [row[metric] for row in matching if row[metric] is not None]
                metrics[metric] = mean(values) if values else None
            summary[variant][model] = metrics
    result = {
        "split_sha256": digest, "test_mines": plan["sites"]["test"], "macro": summary,
        "per_site_seed": rows,
    }
    _save_json(comparison, result)


def _save_json(path, result):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("prepare", "fit", "score"))
    parser.add_argument("--training-config", type=Path, default=Path("final-project/configs/training.json"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    split = args.root / "split.json"
    plan = json.loads(split.read_text())
    digest = sha256_file(split)
    assigned = [mine for names in plan["sites"].values() for mine in names]
    if len(set(assigned)) != len(assigned):
        parser.error("The frozen split assigns a mine to more than one partition.")
    if args.seed is not None and (args.stage != "fit" or args.seed not in plan["seeds"]):
        parser.error("--seed is only valid for fitting a frozen seed.")
    if args.smoke and args.stage != "fit":
        parser.error("--smoke is only valid with fit.")
    if args.stage == "prepare":
        prepare(args.root, plan, digest)
    elif args.stage == "fit":
        fit(args.root, plan, digest, json.loads(args.training_config.read_text()),
            only_seed=args.seed, smoke=args.smoke)
    else:
        score(args.root, plan, digest, json.loads(args.training_config.read_text()))


if __name__ == "__main__":
    main()
