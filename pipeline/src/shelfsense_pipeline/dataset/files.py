"""The downloaded files: where they are, and whether they are the expected ones."""

import hashlib
from pathlib import Path
from typing import Final

import polars as pl

from shelfsense_pipeline.dataset.manifest import FileEntry, Manifest, Split, load_manifest

MANIFEST: Final = Path("data/manifest.json")
RAW_FOLDER: Final = Path("data/raw")


class DatasetError(RuntimeError):
    """The real data is missing, wrong or cannot be fetched. The message says what to do."""


def raw_path(folder: Path, split: Split) -> Path:
    return folder / f"{split}.parquet"


def find_fault(path: Path, entry: FileEntry) -> str | None:
    """Why this is not the file in the manifest, or None when it is."""
    if not path.is_file():
        return "it is missing"
    size = path.stat().st_size
    if size != entry.bytes:
        return f"its size is {size} bytes, expected {entry.bytes}"
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != entry.sha256:
        return f"its SHA-256 is {digest}, expected {entry.sha256}"
    return None


def open_split(
    split: Split, manifest: Manifest | None = None, folder: Path = RAW_FOLDER
) -> pl.LazyFrame:
    """The only way to read the real data. It refuses a file that is not the pinned one."""
    path = raw_path(folder, split)
    entry = (manifest or load_manifest(MANIFEST)).files[split]
    if fault := find_fault(path, entry):
        raise DatasetError(f"Refused to open {path}: {fault}. Run `make data` to fetch it again.")
    return pl.scan_parquet(path, glob=False, hive_partitioning=False)
