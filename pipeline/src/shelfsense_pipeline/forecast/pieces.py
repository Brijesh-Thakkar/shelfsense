"""Finished parts of a long run, kept as Parquet, so that a crash does not start over.

Git ignores the folder. A part is only used again for the same commit, data and settings.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import polars as pl


@dataclass(frozen=True, slots=True)
class Pieces:
    folder: Path

    @classmethod
    def of(cls, work: Path, commit: str, *inputs: object) -> Pieces:
        """`inputs` is everything next to the code that decides the result, as plain settings."""
        digest = hashlib.sha256(repr(inputs).encode()).hexdigest()
        folder = work / f"{commit[:12]}-{digest[:12]}"
        folder.mkdir(parents=True, exist_ok=True)
        return cls(folder)

    def path(self, name: str) -> Path:
        return self.folder / f"{name}.parquet"

    def has(self, name: str) -> bool:
        return self.path(name).is_file()

    def save(self, name: str, table: pl.DataFrame) -> None:
        """The file gets its name only when it is complete."""
        unfinished = self.folder / f"{name}.unfinished"
        table.write_parquet(unfinished)
        unfinished.replace(self.path(name))

    def load(self, name: str) -> pl.DataFrame:
        return pl.read_parquet(self.path(name))
