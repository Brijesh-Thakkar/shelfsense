"""Command line: python -m shelfsense_pipeline.profile profile|tiers"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter
from typing import Final

import numpy as np

from shelfsense_pipeline.dataset.files import MANIFEST, RAW_FOLDER, DatasetError, open_split
from shelfsense_pipeline.dataset.manifest import load_manifest
from shelfsense_pipeline.dataset.settings import SETTINGS, load_settings
from shelfsense_pipeline.profile.measure import measure_profile
from shelfsense_pipeline.profile.report import facts_table, render
from shelfsense_pipeline.profile.settings import PROFILE_SETTINGS, load_profile_settings
from shelfsense_pipeline.profile.tiers import (
    TIER_CUTS,
    find_cuts,
    load_cuts,
    save_cuts,
    series_levels,
)
from shelfsense_pipeline.synthetic.config import load_config
from shelfsense_pipeline.synthetic.generate import generate

REPORT: Final = Path("docs/data-profile.md")
SYNTHETIC_SETTINGS: Final = Path("config/synthetic.yaml")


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


def run_profile(options: argparse.Namespace) -> int:
    """Write the profile, but only when every published fact and the flag check pass."""
    started = perf_counter()
    settings, data = load_profile_settings(options.config), load_settings(SETTINGS).validation
    manifest, days = load_manifest(options.manifest), data.periods["train"].days()
    synthetic = load_config(SYNTHETIC_SETTINGS, settings.synthetic_size)
    profile = measure_profile(
        rows=open_split("train", manifest, options.raw),
        synthetic=generate(synthetic, np.random.default_rng(synthetic.seed)).train.lazy(),
        days=days,
        tolerance=data.sum_tolerance,
        settings=settings,
        cuts=load_cuts(options.tiers),
    )
    print(facts_table(profile.facts))
    print(f"Flag check: {'pass' if profile.flag_check_passed else 'FAIL'}")
    # Linux counts the peak in units of 1024 bytes.
    peak = getrusage(RUSAGE_SELF).ru_maxrss * 1024 / 1e9
    print(f"Took {perf_counter() - started:.1f} seconds, with a peak of {peak:.2f} GB of memory")
    if not profile.passed:
        print(f"Stopped: a check failed, so {options.out} was not written", file=sys.stderr)
        return 1
    options.out.write_text(render(profile, manifest, settings, len(days)), encoding="utf-8")
    print(f"Wrote {options.out}")
    return 0


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m shelfsense_pipeline.profile", description="Measure the training data."
    )
    commands = {"profile": run_profile, "tiers": run_tiers}
    parser.add_argument("command", choices=commands)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--raw", type=Path, default=RAW_FOLDER, help="folder of the real files")
    parser.add_argument("--config", type=Path, default=PROFILE_SETTINGS)
    parser.add_argument("--tiers", type=Path, default=TIER_CUTS, help="file with the cut points")
    parser.add_argument("--out", type=Path, default=REPORT, help="the profile to write")
    options = parser.parse_args(arguments)

    try:
        return commands[options.command](options)
    except (DatasetError, OSError, ValueError) as problem:
        print(f"Stopped: {problem}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
