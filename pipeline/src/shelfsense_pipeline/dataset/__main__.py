"""Command line: python -m shelfsense_pipeline.dataset download"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from shelfsense_pipeline.dataset.download import download
from shelfsense_pipeline.dataset.files import MANIFEST, RAW_FOLDER, DatasetError
from shelfsense_pipeline.dataset.manifest import SPLITS, Manifest, load_manifest
from shelfsense_pipeline.dataset.settings import SETTINGS, Settings, load_settings


def run_download(manifest: Manifest, folder: Path, settings: Settings) -> int:
    for split in SPLITS:
        fetched = download(split, manifest, folder, settings.download)
        action = "downloaded and checked" if fetched else "already here and correct"
        print(f"{split}: {action}, {manifest.files[split].bytes} bytes")
    return 0


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m shelfsense_pipeline.dataset", description="Fetch and check the real data."
    )
    commands = {"download": run_download}
    parser.add_argument("command", choices=commands)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--raw", type=Path, default=RAW_FOLDER, help="folder for the files")
    parser.add_argument("--config", type=Path, default=SETTINGS)
    options = parser.parse_args(arguments)

    try:
        manifest, settings = load_manifest(options.manifest), load_settings(options.config)
        return commands[options.command](manifest, options.raw, settings)
    except (DatasetError, OSError, ValueError) as problem:
        print(f"Stopped: {problem}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
