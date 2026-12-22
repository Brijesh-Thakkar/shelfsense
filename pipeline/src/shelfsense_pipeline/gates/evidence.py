"""Facts about the repo that a gate needs: test results and the Git commit."""

import re
import subprocess
import sys
from collections.abc import Sequence
from typing import Final

# Everything that decides a gate's result. A report must be true for one exact commit.
SOURCES: Final = (
    *("pipeline", "tests", "config", "data", "docs/data-profile.md"),
    *("Makefile", "pyproject.toml", "uv.lock"),
)


def output_of(command: Sequence[str]) -> tuple[int, str]:
    # The commands below are fixed lists, without a shell or any outside input.
    done = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603
    return done.returncode, done.stdout


def run_tests(paths: Sequence[str]) -> tuple[bool, str]:
    """Whether every test passed, and the last line of pytest. A skipped test is not a pass."""
    command = [sys.executable, "-m", "pytest", "--no-cov", "-q", "--color=no", *paths]
    code, shown = output_of(command)
    last = shown.strip().rpartition("\n")[2]
    all_passed = re.fullmatch(r"(\d+) passed in .*", last)
    return code == 0 and all_passed is not None, last.partition(" in ")[0] or "pytest did not run"


def find_commit() -> str:
    code, shown = output_of(["git", "rev-parse", "HEAD"])
    if code:
        raise ValueError("this is not a Git repository with a commit")
    return shown.strip()


def uncommitted() -> list[str]:
    """Changed or new files that could have changed the result."""
    code, shown = output_of(["git", "status", "--porcelain", "--", *SOURCES])
    if code:
        raise ValueError("git status failed")
    return [line[3:] for line in shown.splitlines()]
