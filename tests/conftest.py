"""Shared fixtures. No test may reach the network or use a real API key."""

import os
import socket

import pytest

from techstore_agent.db import init_db

_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Fail any connection that leaves this machine."""
    real_connect = socket.socket.connect
    real_getaddrinfo = socket.getaddrinfo

    def guarded_connect(sock, address):
        if isinstance(address, tuple) and address[0] not in _LOOPBACK:
            raise RuntimeError(f"network access is blocked in tests: {address[0]}")
        return real_connect(sock, address)

    def guarded_getaddrinfo(host, *args, **kwargs):
        if host is not None and host not in _LOOPBACK:
            raise RuntimeError(f"network access is blocked in tests: {host}")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Ignore any API credentials and settings present on the machine."""
    for name in list(os.environ):
        if name.startswith(("ANTHROPIC_", "AGENT_", "JUDGE_")):
            monkeypatch.delenv(name)


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "store.db"
    init_db(path)
    return path
