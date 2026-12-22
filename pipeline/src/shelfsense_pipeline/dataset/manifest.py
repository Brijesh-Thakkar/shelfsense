"""Which files the project uses, read from `data/manifest.json`."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

type Split = Literal["train", "eval"]
SPLITS: Final[tuple[Split, ...]] = ("train", "eval")

# Strict patterns, because these values become a web address.
SOURCE: Final = r"https://huggingface\.co/datasets/[\w-]+/[\w.-]+"
REVISION: Final = r"[0-9a-f]{40}"
REMOTE_PATH: Final = r"data/[\w-]+\.parquet"
SHA256: Final = r"[0-9a-f]{64}"


@dataclass(frozen=True, slots=True)
class FileEntry:
    path: str
    bytes: int
    sha256: str
    rows: int


@dataclass(frozen=True, slots=True)
class Manifest:
    source: str
    license: str
    revision: str
    files: Mapping[Split, FileEntry]

    def url(self, split: Split) -> str:
        """The file at the pinned commit, never at a branch such as `main`."""
        return f"{self.source}/resolve/{self.revision}/{self.files[split].path}"


def require_fields(raw: Any, names: set[str], where: str) -> dict[str, Any]:
    """Refuse anything but exactly these fields."""
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be an object")
    if raw.keys() != names:
        missing, unknown = sorted(names - raw.keys()), sorted(raw.keys() - names)
        raise ValueError(f"{where}: missing fields {missing}, unknown fields {unknown}")
    return raw


def text(raw: dict[str, Any], name: str, pattern: str) -> str:
    value = raw[name]
    if not isinstance(value, str) or not re.fullmatch(pattern, value, re.ASCII):
        raise ValueError(f"{name} must match {pattern}, found {value!r}")
    return value


def whole_number(raw: dict[str, Any], name: str) -> int:
    value = raw[name]
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a whole number above 0, found {value!r}")
    return value


def load_manifest(path: Path) -> Manifest:
    """Read the manifest. A missing, unknown or badly formed field is an error."""
    raw = require_fields(
        json.loads(path.read_text(encoding="utf-8")),
        {"source", "license", "revision", "files"},
        "manifest",
    )
    entries = require_fields(raw["files"], set(SPLITS), "files")
    files: dict[Split, FileEntry] = {}
    for split in SPLITS:
        entry = require_fields(entries[split], {"path", "bytes", "sha256", "rows"}, split)
        files[split] = FileEntry(
            path=text(entry, "path", REMOTE_PATH),
            bytes=whole_number(entry, "bytes"),
            sha256=text(entry, "sha256", SHA256),
            rows=whole_number(entry, "rows"),
        )
    return Manifest(
        source=text(raw, "source", SOURCE),
        license=text(raw, "license", r".+"),
        revision=text(raw, "revision", REVISION),
        files=files,
    )
