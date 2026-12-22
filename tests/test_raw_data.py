"""The real data stays out of Git and out of CI (DATA-7)."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
DATA_COMMAND = re.compile(
    r"make\b.*\b(data|validate-data|tiers|profile|measure-features|gate-g1)\b"
    r"|shelfsense_pipeline\.(dataset|profile|features|gates)"
)


def tracked(*patterns: str) -> list[str]:
    command = ["git", "ls-files", "--", *patterns]
    return subprocess.run(
        command, cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.splitlines()


def test_only_the_manifest_is_committed() -> None:
    assert tracked("data") == ["data/manifest.json"]
    assert tracked("*.parquet", "*.arrow", "*.csv") == []


def test_ci_never_uses_the_real_data() -> None:
    workflows = list((ROOT / ".github" / "workflows").iterdir())

    assert DATA_COMMAND.search("run: make -j2 data")
    assert DATA_COMMAND.search("run: make profile")
    assert workflows
    for path in workflows:
        assert not DATA_COMMAND.search(path.read_text(encoding="utf-8")), path.name
