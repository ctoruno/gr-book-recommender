"""AC5-AC6: the default run is offline, and live tests are opt-in."""

import asyncio
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[3]
BLOCKED = "Network access is blocked"
OUTSIDE_IP = "192.0.2.1"  # Reserved for documentation, so nothing answers there.


@pytest.mark.parametrize("host", ["example.com", OUTSIDE_IP])
def test_ac5_socket_connection_is_blocked(host: str) -> None:
    with pytest.raises(RuntimeError, match=BLOCKED):
        socket.create_connection((host, 80), timeout=1)


def test_ac5_connect_ex_is_blocked() -> None:
    with socket.socket() as sock, pytest.raises(RuntimeError, match=BLOCKED):
        sock.settimeout(1)
        sock.connect_ex((OUTSIDE_IP, 80))


@pytest.mark.parametrize("host", ["example.com", OUTSIDE_IP])
def test_ac5_asyncio_connection_is_blocked(host: str) -> None:
    async def connect() -> None:
        await asyncio.wait_for(asyncio.open_connection(host, 80), timeout=1)

    with pytest.raises(RuntimeError, match=BLOCKED):
        asyncio.run(connect())


def test_ac5_local_connection_works() -> None:
    async def echo() -> bytes:
        async def handle(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            writer.write(await reader.readline())
            await writer.drain()
            writer.close()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        async with server:
            port = server.sockets[0].getsockname()[1]
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(b"hello\n")
            reply = await reader.readline()
            writer.close()
            return reply

    assert asyncio.run(echo()) == b"hello\n"


def collect(*args: str) -> str:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_ac6_live_tests_are_opt_in() -> None:
    live, default = "test_ac11_live_systems_are_ok", "test_ac7_all_ok"
    default_run, live_run = collect(), collect("-m", "live")
    assert default in default_run and live not in default_run
    assert live in live_run and default not in live_run
