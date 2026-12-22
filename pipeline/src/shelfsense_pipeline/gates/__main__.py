"""Command line: python -m shelfsense_pipeline.gates g1"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from shelfsense_pipeline.dataset.files import MANIFEST, RAW_FOLDER
from shelfsense_pipeline.dataset.manifest import load_manifest
from shelfsense_pipeline.dataset.settings import SETTINGS, load_settings
from shelfsense_pipeline.gates.evidence import find_commit
from shelfsense_pipeline.gates.g1 import Inputs, passed, render, run_checks, verdict
from shelfsense_pipeline.profile.settings import PROFILE_SETTINGS, load_profile_settings
from shelfsense_pipeline.profile.tiers import TIER_CUTS

REPORT: Final = Path("docs/gates/G1.md")
PROFILE_PAGE: Final = Path("docs/data-profile.md")


def run_g1(options: argparse.Namespace) -> int:
    """Write the report whether the gate passes or fails."""
    manifest, commit = load_manifest(options.manifest), find_commit()
    checks, facts = run_checks(
        Inputs(
            manifest=manifest,
            raw=options.raw,
            validation=load_settings(options.data_config).validation,
            profile=load_profile_settings(options.profile_config),
            tiers=options.tiers,
            profile_page=options.profile_page,
        )
    )
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_text(render(checks, facts, manifest, commit), encoding="utf-8")
    for check in checks:
        print(f"{verdict(check.passed)}  {check.requirement}: {check.what} ({check.found})")
    print(f"Gate G1: {verdict(passed(checks))}. Dataset {manifest.revision}, commit {commit}")
    print(f"Wrote {options.out}")
    return 0 if passed(checks) else 1


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m shelfsense_pipeline.gates", description="Run a gate and write its report."
    )
    commands = {"g1": run_g1}
    parser.add_argument("gate", choices=commands)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--raw", type=Path, default=RAW_FOLDER, help="folder of the real files")
    parser.add_argument("--data-config", type=Path, default=SETTINGS)
    parser.add_argument("--profile-config", type=Path, default=PROFILE_SETTINGS)
    parser.add_argument("--tiers", type=Path, default=TIER_CUTS)
    parser.add_argument("--profile-page", type=Path, default=PROFILE_PAGE)
    parser.add_argument("--out", type=Path, default=REPORT, help="the report to write")
    options = parser.parse_args(arguments)

    try:
        return commands[options.gate](options)
    except (OSError, ValueError) as problem:
        print(f"Stopped: {problem}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
