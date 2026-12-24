"""AC7-AC11: the doctor command."""

import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import doctor
import pytest

ROOT = Path(__file__).parents[3]


def ok() -> None:
    pass


def test_ac7_all_ok(capsys: pytest.CaptureFixture[str]) -> None:
    code = doctor.main({"One": ok, "Two": ok, "Three": ok})
    assert code == 0
    assert capsys.readouterr().out.splitlines() == ["One: ok", "Two: ok", "Three: ok"]


def test_ac7_checks_the_three_systems() -> None:
    assert list(doctor.CHECKS) == ["Modal", "Dataset host", "Open Library"]


def test_ac8_one_failure_does_not_stop_the_rest(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def unreachable() -> None:
        raise doctor.CheckFailed("example.org did not answer")

    code = doctor.main({"One": unreachable, "Two": ok, "Three": ok})
    assert code == 1
    assert capsys.readouterr().out.splitlines() == [
        "One: FAILED: example.org did not answer",
        "Two: ok",
        "Three: ok",
    ]


def test_ac9_missing_modal_token(tmp_path: Path) -> None:
    # A new process, because Modal reads its configuration on import.
    env = {k: v for k, v in os.environ.items() if not k.startswith("MODAL_")}
    env["MODAL_CONFIG_PATH"] = str(tmp_path / "missing.toml")
    code = "import doctor; raise SystemExit(doctor.main({'Modal': doctor.check_modal}))"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT / "pipelines",
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 1, result.stderr
    assert result.stdout.startswith("Modal: FAILED")
    assert "uv run modal setup" in result.stdout


def test_ac10_error_text_never_reaches_the_output(
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "as-made-up-secret"

    def leaky() -> None:
        raise ValueError(f"bad token {secret}")

    assert doctor.main({"Modal": leaky}) == 1
    output = capsys.readouterr()
    assert secret not in output.out + output.err
    assert "ValueError" in output.out


class Handler(BaseHTTPRequestHandler):
    methods: list[str] = []

    def answer(self) -> None:
        self.methods.append(self.command)
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/file")
        else:
            self.send_response(200 if self.path == "/file" else 404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    do_HEAD = answer
    do_GET = answer

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def server():
    Handler.methods.clear()
    with HTTPServer(("127.0.0.1", 0), Handler) as http:
        thread = threading.Thread(target=http.serve_forever)
        thread.start()
        yield f"http://127.0.0.1:{http.server_port}"
        http.shutdown()
        thread.join()


def test_url_check_follows_redirects_without_downloading(server: str) -> None:
    doctor.check_url(f"{server}/redirect")
    assert Handler.methods == ["HEAD", "HEAD"]


def test_url_check_reports_the_status(server: str) -> None:
    with pytest.raises(doctor.CheckFailed, match="404"):
        doctor.check_url(f"{server}/missing")


def test_url_check_reports_an_unreachable_host(server: str) -> None:
    with pytest.raises(doctor.CheckFailed, match="127.0.0.1"):
        doctor.check_url("http://127.0.0.1:1/file")


@pytest.mark.live
def test_ac11_live_systems_are_ok(capsys: pytest.CaptureFixture[str]) -> None:
    code = doctor.main()
    output = capsys.readouterr().out
    assert code == 0, output
    assert output.splitlines() == [f"{name}: ok" for name in doctor.CHECKS]
