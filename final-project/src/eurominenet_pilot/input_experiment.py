"""Train and score the four matched Siamese input configurations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .cache import sha256_file
from .input_comparison import INPUTS


def _configs(
    workspace: Path, variant: str, base_config: dict, *, model: str = "siamese"
) -> tuple[dict, dict]:
    site = json.loads((workspace / "stacks" / variant / "site.json").read_text())
    bands = site["imagery"]["bands"]
    if bands[10:] != list(INPUTS[variant]) or len(set(bands)) != len(bands):
        raise ValueError(f"site bands do not match {variant}")
    training = {
        **base_config,
        "models": [model],
        "input_configuration": variant,
        "input_bands": bands,
    }
    return site, training


def fit(workspace: Path, variant: str, seed: int, base_config: dict, *, smoke: bool) -> dict:
    from .training import run_training

    _, training = _configs(workspace, variant, base_config)
    runs = "smoke-runs" if smoke else "runs"
    target = workspace / runs / variant / f"seed-{seed}"
    resume = any((target / name).is_file() for name in ("run.json", "latest-training-state.pt"))
    return run_training(
        workspace / "prepared" / variant,
        target,
        "siamese",
        seed,
        training,
        smoke_batches=1 if smoke else None,
        resume=resume,
    )


def score(workspace: Path, base_config: dict, split: str) -> dict:
    from .evaluation import evaluate, freeze_evaluation

    results = workspace / "evaluation" / split
    if (results / "comparison.json").exists():
        raise FileExistsError(f"the comparison already exists: {results}")
    manifests = {
        sha256_file(workspace / "prepared" / variant / "patch_manifest.csv") for variant in INPUTS
    }
    if len(manifests) != 1:
        raise ValueError("the variants were prepared with different patch selections")
    for variant in INPUTS:
        site, training = _configs(workspace, variant, base_config)
        prepared = workspace / "prepared" / variant
        runs = [workspace / "runs" / variant / f"seed-{seed}" for seed in base_config["seeds"]]
        frozen = results / f"{variant}-frozen.json"
        if not frozen.exists():
            freeze_evaluation(prepared, runs, frozen, training, site)
        else:
            recorded = json.loads(frozen.read_text())
            if recorded["training_config"] != training or recorded["site_config"] != site:
                raise ValueError(f"{frozen} belongs to a different experiment")

    comparison = {}
    common_coverage = None
    for variant in INPUTS:
        frozen = results / f"{variant}-frozen.json"
        target = results / variant
        if (target / "evaluation.json").exists():
            rows = json.loads((target / "evaluation.json").read_text())
        else:
            rows = evaluate(
                workspace / "stacks" / variant,
                workspace / "prepared" / variant,
                frozen,
                target,
                split=split,
                allow_test=split == "test",
            )
        if (
            rows["split"] != split
            or rows["evaluation_manifest_sha256"] != sha256_file(frozen)
            or rows["matched_seeds"] != sorted(base_config["seeds"])
        ):
            raise ValueError(f"the scores in {target} belong to a different experiment")
        coverage = {
            (run["seed"], p["year_a"], p["year_b"]): p["valid_mask_sha256"]
            for run in rows["runs"]
            for p in run["pairs"]
        }
        if common_coverage is None:
            common_coverage = coverage
        elif coverage != common_coverage:
            raise ValueError("cannot compare variants scored on different pixels, pairs, or seeds")
        comparison[variant] = rows["models"]["siamese"]["macro"]
    optical_f1 = comparison["optical"]["f1"]
    report = {
        "split": split,
        "seeds": base_config["seeds"],
        "macro": comparison,
        "f1_change_from_optical": {
            variant: metrics["f1"] - optical_f1 for variant, metrics in comparison.items()
        },
    }
    (results / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument(
        "--training-config", type=Path, default=Path("final-project/configs/training.json")
    )
    action = parser.add_subparsers(dest="action", required=True)
    train = action.add_parser("fit", help="fit or resume one variant and seed")
    train.add_argument("variant", choices=INPUTS)
    train.add_argument("--seed", type=int, default=173)
    train.add_argument("--smoke", action="store_true")
    evaluate = action.add_parser("score", help="freeze all runs and compare dense predictions")
    evaluate.add_argument("--split", choices=("validation", "test"), default="validation")
    evaluate.add_argument("--allow-test", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.training_config.read_text())
    if args.action == "fit":
        receipt = fit(args.workspace, args.variant, args.seed, config, smoke=args.smoke)
        result = {
            key: receipt[key]
            for key in (
                "seed",
                "smoke_run",
                "completed_epochs",
                "best_validation_loss",
                "test_split_accessed",
                "checkpoint",
            )
        }
    else:
        if (args.split == "test") != args.allow_test:
            parser.error("held-out scoring requires both --split test and --allow-test")
        result = score(args.workspace, config, args.split)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
