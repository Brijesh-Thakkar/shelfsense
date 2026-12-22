"""The gate must read test results and Git strictly."""

import subprocess
from pathlib import Path

import pytest
from shelfsense_pipeline.gates.evidence import find_commit, run_tests, uncommitted

GOOD = "def test_a() -> None:\n    pass\n"
BAD = "def test_b() -> None:\n    raise ValueError\n"
SKIPPED = "import pytest\n\n\n@pytest.mark.skip\ndef test_c() -> None:\n    pass\n"


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (GOOD, (True, "1 passed")),
        (GOOD + BAD, (False, "1 failed, 1 passed")),
        (GOOD + SKIPPED, (False, "1 passed, 1 skipped")),
        ("", (False, "no tests ran")),
    ],
)
def test_only_a_full_pass_counts(tmp_path: Path, content: str, expected: tuple[bool, str]) -> None:
    path = tmp_path / "test_some.py"
    path.write_text(content, encoding="utf-8")

    assert run_tests([str(path)]) == expected


def git(folder: Path, *arguments: str) -> None:
    name = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    subprocess.run(["git", *name, *arguments], cwd=folder, check=True, capture_output=True)


def test_a_change_that_is_not_committed_is_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    with pytest.raises(ValueError, match="not a Git repository"):
        find_commit()
    with pytest.raises(ValueError, match="git status failed"):
        uncommitted()

    git(tmp_path, "init")
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "a.yaml").write_text("a: 1", encoding="utf-8")
    git(tmp_path, "add", "config/a.yaml")
    git(tmp_path, "commit", "-m", "first")
    (tmp_path / "notes.txt").write_text("this cannot change a result", encoding="utf-8")
    assert len(find_commit()) == 40
    assert uncommitted() == []

    (tmp_path / "config" / "a.yaml").write_text("a: 2", encoding="utf-8")
    assert uncommitted() == ["config/a.yaml"]
