"""Command-line interface for reproducible preparation, training, and evaluation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .acquisition import ARCHIVE_MD5, inventory_archive, verify_archive
from .cache import package_directory
from .environment import environment_report
from .identity import rank_site_candidates
from .io import validate_site
from .prepare import prepare_patches
from .splits import generate_pairs


def _load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(payload: Any, output: Path | None) -> None:
    rendered = json.dumps(payload, indent=2) + "\n"
    if output is None:
        print(rendered, end="")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eurominenet-pilot")
    subparsers = parser.add_subparsers(dest="command", required=True)

    pairs = subparsers.add_parser("pairs", help="write the predeclared 45-pair endpoint split")
    pairs.add_argument("--output", type=Path)

    archive = subparsers.add_parser("archive", help="read-only archive verification and inventory")
    archive_commands = archive.add_subparsers(dest="archive_command", required=True)

    verify = archive_commands.add_parser("verify", help="verify size, MD5, and ZIP readability")
    verify.add_argument("archive", type=Path)
    verify.add_argument("--output", type=Path)

    inventory = archive_commands.add_parser("inventory", help="list sites without extracting data")
    inventory.add_argument("archive", type=Path)
    inventory.add_argument("--output", type=Path)

    checksum = subparsers.add_parser("checksum", help="legacy digest-only archive check")
    checksum.add_argument("archive", type=Path)
    checksum.add_argument("--expected", default=ARCHIVE_MD5)

    locate = subparsers.add_parser("locate-site", help="rank anonymous site folders spatially")
    locate.add_argument("dataset_root", type=Path)
    locate.add_argument("--latitude", type=float)
    locate.add_argument("--longitude", type=float)
    locate.add_argument("--coordinate-source")
    locate.add_argument(
        "--config",
        type=Path,
        default=Path("final-project/configs/bjorkdal.json"),
    )
    locate.add_argument("--country-prefix", default="Sweden_")
    locate.add_argument("--output", type=Path)

    environment = subparsers.add_parser("environment", help="record runtime and storage readiness")
    environment.add_argument("--storage-path", type=Path, default=Path.cwd())
    environment.add_argument("--output", type=Path)

    inspect = subparsers.add_parser("inspect", help="validate annual files and co-registration")
    inspect.add_argument("site_root", type=Path)
    inspect.add_argument("--output", type=Path)

    prepare = subparsers.add_parser("prepare", help="normalize, tile, sample, and write patch data")
    prepare.add_argument("site_root", type=Path)
    prepare.add_argument("output_root", type=Path)
    prepare.add_argument(
        "--config",
        type=Path,
        default=Path("final-project/configs/bjorkdal.json"),
    )

    package_cache = subparsers.add_parser(
        "package-cache", help="create a deterministic Drive-friendly prepared-data archive"
    )
    package_cache.add_argument("source_root", type=Path)
    package_cache.add_argument("archive", type=Path)
    package_cache.add_argument("--arcname")
    package_cache.add_argument("--receipt", type=Path)

    train = subparsers.add_parser(
        "train", help="train one predeclared model without accessing the test split"
    )
    train.add_argument("prepared_root", type=Path)
    train.add_argument("output_root", type=Path)
    train.add_argument("--model", choices=("early_fusion", "siamese"), required=True)
    train.add_argument("--seed", type=int, default=173)
    train.add_argument(
        "--config",
        type=Path,
        default=Path("final-project/configs/training.json"),
    )
    train.add_argument(
        "--smoke-batches",
        type=int,
        help="run one non-final epoch with only this many train and validation batches",
    )
    train.add_argument(
        "--resume",
        action="store_true",
        help="resume an interrupted run from its latest completed epoch",
    )
    freeze = subparsers.add_parser(
        "freeze-evaluation", help="freeze the matched runs and thresholds without reading scenes"
    )
    freeze.add_argument("prepared_root", type=Path)
    freeze.add_argument("manifest", type=Path)
    freeze.add_argument("--runs", type=Path, nargs="+", required=True)
    freeze.add_argument(
        "--training-config", type=Path, default=Path("final-project/configs/training.json")
    )
    freeze.add_argument(
        "--site-config", type=Path, default=Path("final-project/configs/bjorkdal.json")
    )

    evaluation = subparsers.add_parser("evaluate", help="evaluate frozen models on dense scenes")
    evaluation.add_argument("site_root", type=Path)
    evaluation.add_argument("prepared_root", type=Path)
    evaluation.add_argument("manifest", type=Path)
    evaluation.add_argument("output_root", type=Path)
    evaluation.add_argument("--split", choices=("validation", "test"), default="validation")
    evaluation.add_argument(
        "--allow-test", action="store_true", help="explicitly unlock held-out scene reads"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "pairs":
        rows = [pair.__dict__ for pair in generate_pairs()]
        if args.output is None:
            _write_json(rows, None)
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["year_a", "year_b", "split"])
                writer.writeheader()
                writer.writerows(rows)
        return 0
    if args.command == "checksum":
        receipt = verify_archive(
            args.archive,
            expected_size=args.archive.stat().st_size,
            expected_md5=args.expected,
        )
        print(receipt["md5"])
        return 0 if receipt["checks"]["md5_matches"] else 1
    if args.command == "archive":
        if args.archive_command == "verify":
            receipt = verify_archive(args.archive)
            _write_json(receipt, args.output)
            return 0 if receipt["verified"] else 1
        if args.archive_command == "inventory":
            _write_json(inventory_archive(args.archive), args.output)
            return 0
    if args.command == "locate-site":
        config_location = _load_config(args.config)["reference_location_wgs84"]
        overrides = (args.latitude, args.longitude, args.coordinate_source)
        if any(value is not None for value in overrides) and not all(
            value is not None for value in overrides
        ):
            parser.error(
                "latitude, longitude, and coordinate-source must be supplied together when overriding config"
            )
        latitude = args.latitude if args.latitude is not None else config_location["latitude"]
        longitude = args.longitude if args.longitude is not None else config_location["longitude"]
        coordinate_source = args.coordinate_source or (
            f"{config_location['source_title']}; {config_location['source_url']}"
        )
        report = rank_site_candidates(
            args.dataset_root,
            latitude=latitude,
            longitude=longitude,
            coordinate_source=coordinate_source,
            country_prefix=args.country_prefix,
        )
        _write_json(report, args.output)
        return 0 if report["unique_spatial_match"] is not None else 2
    if args.command == "environment":
        _write_json(environment_report(args.storage_path), args.output)
        return 0
    if args.command == "inspect":
        _write_json(validate_site(args.site_root), args.output)
        return 0
    if args.command == "prepare":
        print(
            json.dumps(
                prepare_patches(args.site_root, args.output_root, _load_config(args.config)),
                indent=2,
            )
        )
        return 0
    if args.command == "package-cache":
        print(
            json.dumps(
                package_directory(
                    args.source_root,
                    args.archive,
                    arcname=args.arcname,
                    receipt_path=args.receipt,
                ),
                indent=2,
            )
        )
        return 0
    if args.command == "train":
        from .training import run_training

        result = run_training(
            args.prepared_root,
            args.output_root,
            args.model,
            args.seed,
            _load_config(args.config),
            smoke_batches=args.smoke_batches,
            resume=args.resume,
        )
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "freeze-evaluation":
        from .evaluation import freeze_evaluation

        freeze_evaluation(
            args.prepared_root, args.runs, args.manifest,
            _load_config(args.training_config), _load_config(args.site_config),
        )
        print(args.manifest)
        return 0
    if args.command == "evaluate":
        if args.split == "test" and not args.allow_test:
            parser.error("held-out evaluation requires --allow-test and a frozen manifest")
        if args.split != "test" and args.allow_test:
            parser.error("--allow-test requires --split test")
        from .evaluation import evaluate

        evaluate(
            args.site_root, args.prepared_root, args.manifest, args.output_root,
            split=args.split, allow_test=args.allow_test,
        )
        print(args.output_root / "evaluation.json")
        return 0
    raise AssertionError("unreachable")


if __name__ == "__main__":
    raise SystemExit(main())
