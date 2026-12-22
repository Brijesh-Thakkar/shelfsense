"""Only the exact files in the manifest may be used."""

import hashlib
from pathlib import Path

import pytest
from shelfsense_pipeline.dataset.files import find_fault
from shelfsense_pipeline.dataset.manifest import FileEntry

CONTENT = b"the expected content"
ENTRY = FileEntry(
    path="data/eval.parquet",
    bytes=len(CONTENT),
    sha256=hashlib.sha256(CONTENT).hexdigest(),
    rows=1,
)


def test_the_expected_file_has_no_fault(tmp_path: Path) -> None:
    path = tmp_path / "eval.parquet"
    path.write_bytes(CONTENT)

    assert find_fault(path, ENTRY) is None


@pytest.mark.parametrize(
    ("content", "fault"),
    [
        (None, "missing"),
        (CONTENT + b"!", "its size is 21 bytes, expected 20"),
        (CONTENT[:-1], "its size is 19 bytes, expected 20"),
        (b"T" + CONTENT[1:], "its SHA-256 is"),
    ],
    ids=["missing", "too long", "too short", "one changed byte"],
)
def test_any_other_file_has_a_fault(tmp_path: Path, content: bytes | None, fault: str) -> None:
    path = tmp_path / "eval.parquet"
    if content is not None:
        path.write_bytes(content)

    assert fault in str(find_fault(path, ENTRY))
