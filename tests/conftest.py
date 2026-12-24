"""Block network access in every test that isn't marked `live`."""

import socket
from asyncio.proactor_events import BaseProactorEventLoop
from ipaddress import ip_address
from typing import Any

import pytest


def require_local(host: object) -> None:
    if host in (None, "", b"", "localhost", b"localhost"):
        return
    name = host.decode() if isinstance(host, bytes) else str(host)
    try:
        local = ip_address(name).is_loopback
    except ValueError:
        local = False
    if not local:
        # Not an OSError, so code under test can't mistake it for a real failure.
        raise RuntimeError(
            f"Network access is blocked in default tests: {name}. "
            "Use a fake, or mark the test `live`."
        )


@pytest.fixture(autouse=True)
def block_network(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    if request.node.get_closest_marker("live"):
        return

    connect = socket.socket.connect
    connect_ex = socket.socket.connect_ex
    getaddrinfo = socket.getaddrinfo
    sock_connect = BaseProactorEventLoop.sock_connect

    def check(address: Any) -> None:
        # Unix sockets use a path, not a (host, port) pair, and are always local.
        if isinstance(address, tuple):
            require_local(address[0])

    def guarded_connect(self: socket.socket, address: Any) -> None:
        check(address)
        connect(self, address)

    def guarded_connect_ex(self: socket.socket, address: Any) -> int:
        check(address)
        return connect_ex(self, address)

    def guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        require_local(host)
        return getaddrinfo(host, *args, **kwargs)

    # asyncio on Windows connects without going through socket.connect.
    async def guarded_sock_connect(
        self: BaseProactorEventLoop, sock: socket.socket, address: Any
    ) -> None:
        check(address)
        await sock_connect(self, sock, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    monkeypatch.setattr(BaseProactorEventLoop, "sock_connect", guarded_sock_connect)
