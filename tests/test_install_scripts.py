"""The install scripts must refuse a download whose SHA-256 is not the pinned one (SEC-22)."""

import hashlib
import io
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
TOOLS = ["gitleaks", "trivy"]
PLATFORMS = [
    ("Linux", "x86_64"),
    ("Linux", "aarch64"),
    ("Darwin", "x86_64"),
    ("Darwin", "arm64"),
]

CURL = """
while [ "$1" != --output ]; do shift; done
echo "$3" >> "$FAKES/urls"
cp "$FAKES/download" "$2"
"""
UNAME = """
if [ "$1" = -s ]; then echo "$FAKE_OS"; else echo "$FAKE_ARCH"; fi
"""


def archive(tool: str) -> bytes:
    """A small release archive holding a fake program."""
    body = b"#!/bin/sh\necho fake\n"
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        info = tarfile.TarInfo(tool)
        info.size = len(body)
        tar.addfile(info, io.BytesIO(body))
    return buffer.getvalue()


class Sandbox:
    """A copy of the scripts with a fake `curl` and `uname`, so no test touches the network."""

    def __init__(self, root: Path) -> None:
        self.root = root
        shutil.copytree(SCRIPTS, root / "scripts", ignore=shutil.ignore_patterns(".venv"))
        self.fakes = root / "fakes"
        self.fakes.mkdir()
        self.command("curl", CURL)
        self.command("uname", UNAME)

    def command(self, name: str, body: str) -> None:
        path = self.fakes / name
        path.write_text(f"#!/bin/sh\n{body}")
        path.chmod(0o755)

    def installed(self, tool: str) -> Path:
        return self.root / ".cache" / "bin" / tool

    def urls(self) -> list[str]:
        log = self.fakes / "urls"
        return log.read_text().splitlines() if log.exists() else []

    def install(
        self, tool: str, download: bytes, os_name: str = "Linux", arch: str = "x86_64"
    ) -> subprocess.CompletedProcess[str]:
        (self.fakes / "download").write_bytes(download)
        env = os.environ | {
            "PATH": f"{self.fakes}:{os.environ['PATH']}",
            "FAKES": str(self.fakes),
            "FAKE_OS": os_name,
            "FAKE_ARCH": arch,
        }
        script = self.root / "scripts" / f"install-{tool}.sh"
        return subprocess.run([script], env=env, capture_output=True, text=True, check=False)

    def trust(self, tool: str, download: bytes) -> None:
        """Replace every pinned hash with the hash of `download`."""
        script = self.root / "scripts" / f"install-{tool}.sh"
        digest = hashlib.sha256(download).hexdigest()
        script.write_text(re.sub(r"sha=[0-9a-f]{64}", f"sha={digest}", script.read_text()))


@pytest.fixture
def sandbox(tmp_path: Path) -> Sandbox:
    return Sandbox(tmp_path)


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize(("os_name", "arch"), PLATFORMS)
def test_wrong_hash_is_refused(sandbox: Sandbox, tool: str, os_name: str, arch: str) -> None:
    result = sandbox.install(tool, archive(tool), os_name, arch)
    assert result.returncode != 0
    assert "REFUSED" in result.stderr
    assert not sandbox.installed(tool).exists()
    assert not list((sandbox.root / ".cache").glob("install.*"))


@pytest.mark.parametrize("tool", TOOLS)
def test_right_hash_is_installed_once(sandbox: Sandbox, tool: str) -> None:
    sandbox.trust(tool, archive(tool))
    for _ in range(2):
        result = sandbox.install(tool, archive(tool))
        assert result.returncode == 0, result.stderr
    assert os.access(sandbox.installed(tool), os.X_OK)
    assert len(sandbox.urls()) == 1


@pytest.mark.parametrize("tool", TOOLS)
def test_each_platform_has_its_own_hash_and_file(sandbox: Sandbox, tool: str) -> None:
    script = (SCRIPTS / f"install-{tool}.sh").read_text()
    assert len(set(re.findall(r"sha=([0-9a-f]{64})\b", script))) == len(PLATFORMS)
    for os_name, arch in PLATFORMS:
        sandbox.install(tool, b"", os_name, arch)
    assert len(set(sandbox.urls())) == len(PLATFORMS)


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize(("os_name", "arch"), [("Windows_NT", "x86_64"), ("Linux", "riscv64")])
def test_unknown_platform_is_refused(sandbox: Sandbox, tool: str, os_name: str, arch: str) -> None:
    result = sandbox.install(tool, archive(tool), os_name, arch)
    assert result.returncode != 0
    assert "Unsupported" in result.stderr
    assert sandbox.urls() == []
