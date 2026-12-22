"""Fetch the files of the manifest. Standard library only, and it never runs remote code."""

from http.client import HTTPException, HTTPMessage
from pathlib import Path
from typing import IO, Final
from urllib.parse import urlsplit
from urllib.request import (
    BaseHandler,
    HTTPRedirectHandler,
    OpenerDirector,
    Request,
    build_opener,
)

from shelfsense_pipeline.dataset.files import DatasetError, find_fault, raw_path
from shelfsense_pipeline.dataset.manifest import Manifest, Split
from shelfsense_pipeline.dataset.settings import DownloadSettings

# Hugging Face sends large files from its own storage hosts, which all end in the second name.
HUB_HOST: Final = "huggingface.co"
STORAGE_SUFFIX: Final = ".hf.co"


def require_allowed(url: str) -> None:
    """Refuse any address except HTTPS on a Hugging Face host."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    # Comparing the whole network part also refuses user names and ports.
    if (
        parts.scheme != "https"
        or parts.netloc.lower() != host
        or not (host == HUB_HOST or host.endswith(STORAGE_SUFFIX))
    ):
        raise DatasetError(f"Refused to download from {parts.scheme}://{parts.netloc}")


class CheckedRedirects(HTTPRedirectHandler):
    """Apply the same rule to every redirect, before connecting to it."""

    def redirect_request(
        self, req: Request, fp: IO[bytes], code: int, msg: str, headers: HTTPMessage, newurl: str
    ) -> Request | None:
        require_allowed(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def make_opener(*extra: BaseHandler) -> OpenerDirector:
    """Tests pass a handler that answers instead of the network."""
    return build_opener(CheckedRedirects, *extra)


def save(
    url: str, target: Path, limit: int, settings: DownloadSettings, web: OpenerDirector
) -> None:
    """Stream to disk, and stop as soon as more than `limit` bytes arrive."""
    received = 0
    with web.open(url, timeout=settings.timeout_seconds) as response, target.open("wb") as file:
        while chunk := response.read(settings.chunk_bytes):
            received += len(chunk)
            if received > limit:
                raise DatasetError(f"the server sent more than the expected {limit} bytes")
            file.write(chunk)


def download(
    split: Split,
    manifest: Manifest,
    folder: Path,
    settings: DownloadSettings,
    web: OpenerDirector | None = None,
) -> bool:
    """Put one checked file in place. Returns False when a correct one was already there."""
    entry, path = manifest.files[split], raw_path(folder, split)
    if find_fault(path, entry) is None:
        return False
    url = manifest.url(split)
    require_allowed(url)
    folder.mkdir(parents=True, exist_ok=True)
    # A fixed name, so a run that was killed cannot leave more than one part behind.
    part = path.with_name(f"{path.name}.part")
    try:
        save(url, part, entry.bytes, settings, web or make_opener())
        if fault := find_fault(part, entry):
            raise DatasetError(fault)
        part.replace(path)
    except (OSError, HTTPException, DatasetError) as problem:
        raise DatasetError(f"Could not download {split}, and kept nothing: {problem}") from problem
    finally:
        part.unlink(missing_ok=True)
    return True
