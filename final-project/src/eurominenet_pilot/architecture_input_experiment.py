"""Complete the matched Björkdal architecture and input comparison."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from .cache import sha256_file
from .evaluation import evaluate, freeze_evaluation, read_run_record
from .input_comparison import INPUTS
from .input_experiment import _configs
from .splits import generate_pairs
from .training import run_training

NEW_MODELS = {
    variant: ("early_fusion", "siamese") if variant == "optical" else ("early_fusion",)
    for variant in INPUTS
}


def _new_config(workspace: Path, variant: str, model: str, base_config: dict) -> tuple[dict, dict]:
    site, config = _configs(workspace, variant, base_config, model=model)
    config["patch_manifest_sha256"] = sha256_file(
        workspace / "prepared" / variant / "patch_manifest.csv"
    )
    return site, config


def fit(
    workspace: Path,
    output: Path,
    variant: str,
    model: str,
    seed: int,
    base_config: dict,
    *,
    epoch_callback: Callable[[dict], None] | None = None,
) -> dict:
    if model not in NEW_MODELS.get(variant, ()) or seed not in base_config["seeds"]:
        raise ValueError("Select a predeclared input, model, and seed.")
    _, config = _new_config(workspace, variant, model, base_config)
    run = output / "runs" / variant / model / f"seed-{seed}"
    prepared = workspace / "prepared" / variant
    receipt = run / "run.json"
    if receipt.is_file():
        record = read_run_record(run, config, sha256_file(prepared / "normalization.json"))
        if (record["model"], record["seed"]) != (model, seed):
            raise ValueError(f"Unexpected run identity in {run}")
        return json.loads(receipt.read_text())
    return run_training(
        prepared,
        run,
        model,
        seed,
        config,
        resume=(run / "latest-training-state.pt").is_file(),
        epoch_callback=epoch_callback,
    )


def _verify_manifest(
    manifest: Path, prepared: Path, site: dict, config: dict, seeds: list[int]
) -> dict:
    frozen = json.loads(manifest.read_text())
    if (
        frozen["version"] != 1
        or frozen["training_config"] != config
        or frozen["site_config"] != site
        or frozen["normalization_sha256"] != sha256_file(prepared / "normalization.json")
        or frozen["matched_seeds"] != seeds
    ):
        raise ValueError(f"Frozen settings differ for {manifest}")
    return frozen


def _read_scores(target: Path, manifest: Path, models: list[str], seeds: list[int]) -> dict:
    report = json.loads((target / "evaluation.json").read_text())
    if (
        report["split"] != "test"
        or report["evaluation_manifest_sha256"] != sha256_file(manifest)
        or report["matched_seeds"] != seeds
        or set(report["models"]) != set(models)
        or sorted((run["model"], run["seed"]) for run in report["runs"])
        != sorted((model, seed) for model in models for seed in seeds)
    ):
        raise ValueError(f"Held-out scores differ from the expected frozen cohort in {target}")
    return report


def score(workspace: Path, output: Path, pilot: Path, base_config: dict) -> dict:
    seeds = sorted(base_config["seeds"])
    results = output / "evaluation" / "test"
    manifests = {
        sha256_file(workspace / "prepared" / variant / "patch_manifest.csv") for variant in INPUTS
    }
    if len(manifests) != 1:
        raise ValueError("Input configurations use different patch selections.")
    patch_manifest_sha256, = manifests

    jobs = []
    for variant, new_models in NEW_MODELS.items():
        prepared = workspace / "prepared" / variant
        if variant != "optical":
            site, config = _configs(workspace, variant, base_config)
            existing = pilot / "evaluation" / "test"
            siamese = existing / f"{variant}-frozen.json"
            _verify_manifest(siamese, prepared, site, config, seeds)
            jobs.append((variant, siamese, existing / variant, ["siamese"], False))

        for model in new_models:
            site, config = _new_config(workspace, variant, model, base_config)
            manifest = results / f"{variant}-{model}-frozen.json"
            if not manifest.exists():
                runs = [output / "runs" / variant / model / f"seed-{seed}" for seed in seeds]
                freeze_evaluation(prepared, runs, manifest, config, site)
            _verify_manifest(manifest, prepared, site, config, seeds)
            jobs.append((variant, manifest, results / variant / model, [model], True))

    expected_pairs = {(pair.year_a, pair.year_b) for pair in generate_pairs() if pair.split == "test"}
    reference = None
    matrix = {variant: {} for variant in INPUTS}
    for variant, manifest, target, models, rescore in jobs:
        prepared = workspace / "prepared" / variant
        if rescore and not target.exists():
            print(f"Scoring {variant} ({', '.join(models)})", flush=True)
            evaluate(workspace / "stacks" / variant, prepared, manifest, target,
                     split="test", allow_test=True)
        report = _read_scores(target, manifest, models, seeds)
        for run in report["runs"]:
            coverage = {
                (pair["year_a"], pair["year_b"]): pair["valid_mask_sha256"] for pair in run["pairs"]
            }
            if set(coverage) != expected_pairs or len(run["pairs"]) != len(expected_pairs):
                raise ValueError(f"Unexpected test pairs in {target}")
            if reference is None:
                reference = coverage
            if coverage != reference:
                raise ValueError(f"Valid pixel masks differ in {target}")
            cell = matrix[variant].setdefault(run["model"], {
                "macro": report["models"][run["model"]]["macro"],
                "f1_by_seed": {},
                "evaluation": str(target / "evaluation.json"),
            })
            cell["f1_by_seed"][str(run["seed"])] = run["macro"]["f1"]

    report = {
        "split": "test",
        "pairs": len(expected_pairs),
        "seeds": seeds,
        "patch_manifest_sha256": patch_manifest_sha256,
        "matrix": matrix,
    }
    path = results / "comparison.json"
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    pending.replace(path)
    return report
