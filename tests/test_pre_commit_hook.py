"""The pre-commit hook must block a commit when a check fails or cannot run (SEC-22)."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

HOOK = Path(__file__).parents[1] / ".githooks" / "pre-commit"


class Repo:
    """A throwaway Git repo that uses the real hook with a fake Gitleaks and a fake `make`."""

    def __init__(self, root: Path) -> None:
        self.root = root
        (root / ".githooks").mkdir()
        shutil.copy(HOOK, root / ".githooks" / "pre-commit")
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")} | {
            "PATH": f"{root / 'fakes'}:{os.environ['PATH']}",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_SYSTEM": os.devnull,
            "GIT_AUTHOR_NAME": "test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }
        self.git("init", "--quiet")
        self.git("config", "core.hooksPath", ".githooks")
        self.fake(root / ".cache" / "bin" / "gitleaks", 0)
        self.fake(root / "fakes" / "make", 0)

    def fake(self, path: Path, exit_code: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        log = self.root / f"{path.name}.log"
        path.write_text(f'#!/bin/sh\necho "$@" >> "{log}"\nexit {exit_code}\n')
        path.chmod(0o755)

    def git(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=self.root,
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )

    def commit(self, name: str) -> subprocess.CompletedProcess[str]:
        (self.root / name).write_text("{}\n")
        self.git("add", name)
        return self.git("commit", "-m", "test")

    def calls(self, name: str) -> str:
        log = self.root / f"{name}.log"
        return log.read_text() if log.exists() else ""

    def has_commit(self) -> bool:
        return self.git("rev-parse", "--verify", "HEAD").returncode == 0


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    return Repo(tmp_path)


def test_clean_commit_passes(repo: Repo) -> None:
    result = repo.commit("a.py")
    assert result.returncode == 0, result.stderr
    assert "--staged" in repo.calls("gitleaks")
    assert "--redact" in repo.calls("gitleaks")
    assert "lint-python" in repo.calls("make")
    assert "lint-node-fast" not in repo.calls("make")


@pytest.mark.parametrize("name", ["a.ts", "a.tsx", "a.js", "package.json", "wrangler.jsonc"])
def test_web_files_are_linted(repo: Repo, name: str) -> None:
    repo.commit(name)
    assert "lint-node-fast" in repo.calls("make")


def test_missing_gitleaks_blocks_and_names_the_fix(repo: Repo) -> None:
    (repo.root / ".cache" / "bin" / "gitleaks").unlink()
    result = repo.commit("a.py")
    assert not repo.has_commit()
    assert "scripts/install-gitleaks.sh" in result.stderr


def test_a_found_secret_blocks(repo: Repo) -> None:
    repo.fake(repo.root / ".cache" / "bin" / "gitleaks", 1)
    result = repo.commit("a.py")
    assert not repo.has_commit()
    assert "Commit blocked" in result.stderr


def test_a_lint_error_blocks(repo: Repo) -> None:
    repo.fake(repo.root / "fakes" / "make", 2)
    repo.commit("a.py")
    assert not repo.has_commit()


def test_hook_is_executable() -> None:
    assert os.access(HOOK, os.X_OK)
