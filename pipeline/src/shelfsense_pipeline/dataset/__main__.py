"""Command line: python -m shelfsense_pipeline.dataset download|validate"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from shelfsense_pipeline.dataset.download import download
from shelfsense_pipeline.dataset.files import MANIFEST, RAW_FOLDER, DatasetError, open_split
from shelfsense_pipeline.dataset.manifest import SPLITS, Manifest, load_manifest
from shelfsense_pipeline.dataset.settings import SETTINGS, Settings, load_settings
from shelfsense_pipeline.dataset.validate import Finding, validate


def run_download(manifest: Manifest, folder: Path, settings: Settings) -> bool:
    for split in SPLITS:
        fetched = download(split, manifest, folder, settings.download)
        action = "downloaded and checked" if fetched else "already here and correct"
        print(f"{split}: {action}, {manifest.files[split].bytes} bytes")
    return True


def describe(kind: str, finding: Finding) -> str:
    examples = f" (for example: {'; '.join(finding.examples)})" if finding.examples else ""
    return f"  {kind}: {finding.rule}: {finding.count}{examples}"


def run_validate(manifest: Manifest, folder: Path, settings: Settings) -> bool:
    """Report on every file, even when the first one is broken."""
    valid = True
    for split in SPLITS:
        entry, limits = manifest.files[split], settings.validation
        rows = open_split(split, manifest, folder)
        report = validate(rows, entry.rows, limits.periods[split].days(), limits)
        valid = valid and report.passed
        status = "valid" if report.passed else "BROKEN" if report.errors else "INCOMPLETE"
        print(f"{split}: {status}, SHA-256 matches, {len(report.skipped)} rules skipped")
        for finding in report.errors:
            print(describe("error", finding))
        for finding in report.oddities:
            print(describe("known oddity", finding))
        for skipped in report.skipped:
            print(f"  skipped: {skipped.rule}: {skipped.reason}")
    return valid


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m shelfsense_pipeline.dataset", description="Fetch and check the real data."
    )
    commands = {"download": run_download, "validate": run_validate}
    parser.add_argument("command", choices=commands)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--raw", type=Path, default=RAW_FOLDER, help="folder for the files")
    parser.add_argument("--config", type=Path, default=SETTINGS)
    options = parser.parse_args(arguments)

    try:
        manifest, settings = load_manifest(options.manifest), load_settings(options.config)
        return 0 if commands[options.command](manifest, options.raw, settings) else 1
    except (DatasetError, OSError, ValueError) as problem:
        print(f"Stopped: {problem}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
