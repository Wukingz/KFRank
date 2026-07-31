#!/usr/bin/env python3
"""Run KFRank's final branch-wise controller on user-supplied stage outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kfrank import run_kfrank_from_files


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply source-calibrated branch-wise KFRank control."
    )
    parser.add_argument("--intervened", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "configs"
        / "kfrank_default.json",
    )
    parser.add_argument(
        "--projects",
        help="Comma-separated target projects; inferred from input when omitted.",
    )
    parser.add_argument("--core-variant", default=None)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    projects = (
        tuple(value.strip() for value in args.projects.split(",") if value.strip())
        if args.projects
        else None
    )
    paths = run_kfrank_from_files(
        intervened_path=args.intervened,
        reference_path=args.reference,
        routes_path=args.routes,
        output_dir=args.output_dir,
        core_variant=args.core_variant or config["core_variant"],
        projects=projects,
        quantile_grid=config["routing"]["quantile_grid"],
        source_feasibility_tolerance=config["routing"][
            "source_feasibility_tolerance"
        ],
    )
    print(json.dumps({name: str(path) for name, path in paths.items()}, indent=2))


if __name__ == "__main__":
    main()
