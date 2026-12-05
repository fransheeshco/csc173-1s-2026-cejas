"""Command-line interface for reproducible data preparation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .io import validate_site
from .prepare import file_md5, prepare_patches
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

    checksum = subparsers.add_parser("checksum", help="verify an already-downloaded archive")
    checksum.add_argument("archive", type=Path)
    checksum.add_argument("--expected", default="dce6d4663148e5c5ffd630c0683d828a")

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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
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
        actual = file_md5(args.archive)
        print(actual)
        return 0 if actual.lower() == args.expected.lower() else 1
    if args.command == "inspect":
        _write_json(validate_site(args.site_root), args.output)
        return 0
    if args.command == "prepare":
        print(json.dumps(prepare_patches(args.site_root, args.output_root, _load_config(args.config)), indent=2))
        return 0
    raise AssertionError("unreachable")


if __name__ == "__main__":
    raise SystemExit(main())
