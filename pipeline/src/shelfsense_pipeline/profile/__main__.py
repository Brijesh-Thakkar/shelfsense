"""Command line: python -m shelfsense_pipeline.profile tiers"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from shelfsense_pipeline.dataset.files import MANIFEST, RAW_FOLDER, DatasetError, open_split
from shelfsense_pipeline.dataset.manifest import load_manifest
from shelfsense_pipeline.dataset.settings import SETTINGS, load_settings
from shelfsense_pipeline.profile.settings import PROFILE_SETTINGS, load_profile_settings
from shelfsense_pipeline.profile.tiers import TIER_CUTS, find_cuts, save_cuts, series_levels


def run_tiers(options: argparse.Namespace) -> int:
    """Save the cut points of the demand tiers, once."""
    settings = load_profile_settings(options.config)
    days = load_settings(SETTINGS).validation.periods["train"].days()
    rows = open_split("train", load_manifest(options.manifest), options.raw)
    span = settings.tier_days
    levels = series_levels(rows, span.of(days), settings.tier_level_decimals)
    cuts = find_cuts(levels, span.first, span.last)
    save_cuts(cuts, options.tiers)
    print(f"Wrote {options.tiers}: low up to {cuts.low_max}, medium up to {cuts.medium_max}")
    return 0


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m shelfsense_pipeline.profile", description="Measure the training data."
    )
    commands = {"tiers": run_tiers}
    parser.add_argument("command", choices=commands)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--raw", type=Path, default=RAW_FOLDER, help="folder of the real files")
    parser.add_argument("--config", type=Path, default=PROFILE_SETTINGS)
    parser.add_argument("--tiers", type=Path, default=TIER_CUTS, help="file with the cut points")
    options = parser.parse_args(arguments)

    try:
        return commands[options.command](options)
    except (DatasetError, OSError, ValueError) as problem:
        print(f"Stopped: {problem}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
