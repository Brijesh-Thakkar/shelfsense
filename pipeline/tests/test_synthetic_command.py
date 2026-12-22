"""The command must write the files and say what they are for."""

from pathlib import Path

import pytest
from shelfsense_pipeline.synthetic.__main__ import main

CONFIG = str(Path(__file__).parents[2] / "config" / "synthetic.yaml")


def test_the_command_writes_the_same_files_as_the_fixture(
    tmp_path: Path, tiny_folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["--size", "tiny", "--out", str(tmp_path / "new" / "folder"), "--config", CONFIG])

    for expected in tiny_folder.iterdir():
        assert (tmp_path / "new" / "folder" / expected.name).read_bytes() == expected.read_bytes()
    assert "not a result" in capsys.readouterr().out


def test_an_unknown_size_is_explained(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--size", "huge", "--out", str(tmp_path), "--config", CONFIG])

    assert "Choose from: tiny, small" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []
