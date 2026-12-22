"""A download is either exactly the expected file or nothing. No test here uses the network."""

import hashlib
from collections.abc import Mapping
from email.message import Message
from io import BytesIO
from pathlib import Path
from urllib.request import BaseHandler, Request
from urllib.response import addinfourl

import pytest
from shelfsense_pipeline.dataset.download import download, make_opener, require_allowed
from shelfsense_pipeline.dataset.files import DatasetError
from shelfsense_pipeline.dataset.manifest import FileEntry, Manifest
from shelfsense_pipeline.dataset.settings import DownloadSettings, load_settings

SETTINGS = Path(__file__).parents[2] / "config" / "data.yaml"
CONTENT = b"0123456789" * 10
ENTRY = FileEntry(
    path="data/eval.parquet",
    bytes=len(CONTENT),
    sha256=hashlib.sha256(CONTENT).hexdigest(),
    rows=1,
)
PINNED = Manifest(
    source="https://huggingface.co/datasets/a/b",
    license="CC-BY-4.0",
    revision="0" * 40,
    files={"train": ENTRY, "eval": ENTRY},
)
START = PINNED.url("eval")
STORAGE = "https://us.aws.cdn.hf.co/file"
SMALL_CHUNKS = DownloadSettings(timeout_seconds=1, chunk_bytes=7)


class Body(BytesIO):
    """Content that can break off, like a lost connection or Ctrl+C."""

    def __init__(self, content: bytes, error: BaseException | None = None) -> None:
        super().__init__(content)
        self.error = error

    def read(self, size: int | None = -1, /) -> bytes:
        chunk = super().read(size)
        if not chunk and self.error:
            raise self.error
        return chunk


class FakeWeb(BaseHandler):
    """Answers each address with a redirect (text) or a body, and records what was asked for."""

    # Before urllib's own handlers, which would open a connection.
    handler_order = 100

    def __init__(self, answers: Mapping[str, str | Body]) -> None:
        self.answers = answers
        self.asked: list[str] = []

    def https_open(self, request: Request) -> addinfourl:
        self.asked.append(request.full_url)
        answer = self.answers[request.full_url]
        headers = Message()
        if isinstance(answer, str):
            headers["Location"] = answer
            answer, code = Body(b""), 302
        else:
            code = 200
        response = addinfourl(answer, headers, request.full_url, code)
        response.msg = "fake"  # type: ignore[attr-defined]
        return response

    http_open = https_open


def fetch(folder: Path, web: FakeWeb) -> bool:
    return download("eval", PINNED, folder, SMALL_CHUNKS, make_opener(web))


def test_the_settings_file_is_complete() -> None:
    assert load_settings(SETTINGS).download.timeout_seconds > 0


def test_a_file_is_fetched_through_a_redirect_once(tmp_path: Path) -> None:
    web = FakeWeb({START: STORAGE, STORAGE: Body(CONTENT)})
    raw = tmp_path / "data" / "raw"

    assert fetch(raw, web) is True
    assert fetch(raw, web) is False

    assert web.asked == [START, STORAGE]
    assert [(path.name, path.read_bytes()) for path in raw.iterdir()] == [("eval.parquet", CONTENT)]


@pytest.mark.parametrize(
    "url",
    [
        "http://huggingface.co/file",
        "ftp://huggingface.co/file",
        "file:///etc/passwd",
        "https://example.com/file",
        "https://hf.co.example.com/file",
        "https://evilhf.co/file",
        "https://huggingface.co.example.com/file",
        "https://huggingface.co@example.com/file",
        "https://example.com\\@huggingface.co/file",
        "https://huggingface.co:8443/file",
    ],
)
def test_other_addresses_are_refused(url: str) -> None:
    with pytest.raises(DatasetError, match="Refused"):
        require_allowed(url)


@pytest.mark.parametrize("target", ["https://example.com/file", "http://us.aws.cdn.hf.co/file"])
@pytest.mark.parametrize("first_hop", [True, False], ids=["first redirect", "second redirect"])
def test_a_redirect_elsewhere_is_never_followed(
    tmp_path: Path, target: str, first_hop: bool
) -> None:
    answers: dict[str, str | Body] = {target: Body(CONTENT)}
    answers |= {START: target} if first_hop else {START: STORAGE, STORAGE: target}
    web = FakeWeb(answers)

    with pytest.raises(DatasetError, match="Refused"):
        fetch(tmp_path, web)

    assert target not in web.asked
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (Body(b"X" + CONTENT[1:]), "SHA-256"),
        (Body(CONTENT[:-1]), "size is 99 bytes, expected 100"),
        (Body(CONTENT + b"!", ConnectionError("read past the limit")), "more than the expected"),
        (Body(CONTENT[:50], ConnectionError("connection lost")), "connection lost"),
    ],
    ids=["one changed byte", "too short", "too long", "interrupted"],
)
def test_a_bad_download_leaves_nothing(tmp_path: Path, body: Body, reason: str) -> None:
    with pytest.raises(DatasetError, match=reason):
        fetch(tmp_path, FakeWeb({START: body}))

    assert list(tmp_path.iterdir()) == []


def test_stopping_by_hand_leaves_nothing(tmp_path: Path) -> None:
    with pytest.raises(KeyboardInterrupt):
        fetch(tmp_path, FakeWeb({START: Body(CONTENT[:50], KeyboardInterrupt())}))

    assert list(tmp_path.iterdir()) == []


def test_a_wrong_file_is_replaced_only_by_a_correct_one(tmp_path: Path) -> None:
    path = tmp_path / "eval.parquet"
    path.write_bytes(b"wrong")

    with pytest.raises(DatasetError):
        fetch(tmp_path, FakeWeb({START: Body(b"also wrong")}))
    assert path.read_bytes() == b"wrong"

    assert fetch(tmp_path, FakeWeb({START: Body(CONTENT)})) is True
    assert path.read_bytes() == CONTENT
