"""AC1-AC5: the raw files are fetched once, checked, and never overwritten."""

import gzip
import hashlib
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import download
import pytest

from grbookrec.data.raw import FILES, RawFile

CONTENT = {"one.json": b'{"id": 1}\n' * 500, "two.json": b'{"id": 2}\n' * 700}
FAKE_FILES = [
    RawFile(name, len(data), hashlib.sha256(data).hexdigest())
    for name, data in CONTENT.items()
]


class Host:
    """A local dataset host. Tests change `bodies` to break it."""

    def __init__(self) -> None:
        self.bodies = {f"/{k}.gz": gzip.compress(v) for k, v in CONTENT.items()}
        self.requests: list[str] = []
        self.url = ""


@pytest.fixture
def host() -> Iterator[Host]:
    state = Host()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            state.requests.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(state.bodies[self.path])

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_port}/"
    yield state
    server.shutdown()
    server.server_close()


def names(folder: Path) -> set[str]:
    return {path.name for path in folder.iterdir()}


def test_ac1_missing_files_are_downloaded(tmp_path: Path, host: Host) -> None:
    raw = tmp_path / "raw"
    assert download.main(FAKE_FILES, raw, host.url) == 0
    assert {p.name: p.read_bytes() for p in raw.iterdir()} == CONTENT


def test_ac2_second_run_changes_nothing(
    tmp_path: Path, host: Host, capsys: pytest.CaptureFixture[str]
) -> None:
    download.main(FAKE_FILES, tmp_path, host.url)
    before = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    host.requests.clear()
    capsys.readouterr()

    assert download.main(FAKE_FILES, tmp_path, host.url) == 0
    assert host.requests == []
    assert {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()} == before
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == CONTENT
    assert capsys.readouterr().out.splitlines() == ["one.json: ok", "two.json: ok"]


@pytest.mark.parametrize("wrong", [b"short", b"x" * len(CONTENT["one.json"])])
def test_ac3_wrong_file_is_reported_and_kept(
    tmp_path: Path, host: Host, capsys: pytest.CaptureFixture[str], wrong: bytes
) -> None:
    download.main(FAKE_FILES, tmp_path, host.url)
    (tmp_path / "one.json").write_bytes(wrong)
    host.requests.clear()
    capsys.readouterr()

    assert download.main(FAKE_FILES, tmp_path, host.url) == 1
    assert (tmp_path / "one.json").read_bytes() == wrong
    assert host.requests == []
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("one.json: FAILED") and lines[1] == "two.json: ok"


@pytest.mark.parametrize(
    "body",
    [
        gzip.compress(CONTENT["one.json"])[:-20],
        gzip.compress(b"something else"),
        b"<html>not a gzip file</html>",
    ],
    ids=["cut off", "wrong content", "not gzip"],
)
def test_ac4_bad_download_leaves_no_file(
    tmp_path: Path, host: Host, body: bytes
) -> None:
    good = host.bodies["/one.json.gz"]
    host.bodies["/one.json.gz"] = body
    assert download.main(FAKE_FILES, tmp_path, host.url) == 1
    assert "one.json" not in names(tmp_path)

    host.bodies["/one.json.gz"] = good
    assert download.main(FAKE_FILES, tmp_path, host.url) == 0
    assert names(tmp_path) == set(CONTENT)


@pytest.mark.live
def test_ac5_real_files_are_ok(capsys: pytest.CaptureFixture[str]) -> None:
    assert download.main() == 0
    expected = [f"{file.name}: ok" for file in FILES]
    assert len(expected) == 6
    assert capsys.readouterr().out.splitlines() == expected
