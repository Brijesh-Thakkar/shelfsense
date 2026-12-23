"""Only the exact files in the manifest may be used."""

import hashlib
from pathlib import Path

import pytest
from shelfsense_pipeline.dataset.files import DatasetError, find_fault, open_split
from shelfsense_pipeline.dataset.manifest import FileEntry, load_manifest
from shelfsense_pipeline.synthetic.generate import Dataset

SOURCE = Path(__file__).parents[1] / "src"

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


def test_the_pinned_files_open(tiny: Dataset, tiny_folder: Path, tiny_manifest: Path) -> None:
    assert (
        open_split("train", load_manifest(tiny_manifest), tiny_folder).collect().equals(tiny.train)
    )
    assert open_split("eval", load_manifest(tiny_manifest), tiny_folder).collect().equals(tiny.eval)


def test_one_changed_byte_stops_the_file_from_opening(
    tmp_path: Path, tiny_folder: Path, tiny_manifest: Path
) -> None:
    content = bytearray((tiny_folder / "eval.parquet").read_bytes())
    content[len(content) // 2] ^= 1
    (tmp_path / "eval.parquet").write_bytes(content)

    with pytest.raises(DatasetError, match=r"SHA-256.*Run `make data`"):
        open_split("eval", load_manifest(tiny_manifest), tmp_path)


def test_a_missing_file_says_what_to_do(tmp_path: Path, tiny_manifest: Path) -> None:
    with pytest.raises(DatasetError, match=r"missing.*Run `make data`"):
        open_split("train", load_manifest(tiny_manifest), tmp_path)


def test_no_other_code_names_the_raw_folder() -> None:
    users = {
        path.relative_to(SOURCE / "shelfsense_pipeline").as_posix()
        for path in SOURCE.rglob("*.py")
        if any(name in path.read_text(encoding="utf-8") for name in ("data/raw", "RAW_FOLDER"))
    }

    # The commands only pass the folder on.
    parts = ("dataset", "features", "forecast", "gates", "judge", "profile", "recovery")
    commands = {f"{part}/__main__.py" for part in parts}
    assert users == {"dataset/files.py", *commands}
