"""The HTTP API with a scripted model."""

import os
import socket
import subprocess
import sys
import time

import anthropic
import httpx2
import pytest
from fakes import FakeClient, response, text, tool_use
from fastapi.testclient import TestClient

from techstore_agent.config import Settings
from techstore_agent.server import build_agent, create_app

REQUEST = httpx2.Request("POST", "http://anthropic.invalid/v1/messages")


@pytest.fixture
def serve(tmp_path):
    def build(*script, **env):
        settings = Settings.from_env({"AGENT_DB_PATH": str(tmp_path / "store.db"), **env})
        fake = FakeClient(*script)
        app = create_app(settings, build_agent(settings, client=fake))
        return TestClient(app), fake

    return build


def test_health(serve):
    client, fake = serve()

    result = client.get("/health")

    assert result.status_code == 200
    assert result.json() == {"status": "ok", "model": "claude-sonnet-5-5"}
    assert fake.requests == []


def test_model_comes_from_the_environment(serve):
    client, fake = serve(response(text("Hi")), ANTHROPIC_MODEL="model-from-env")

    client.post("/chat", json={"session_id": "a", "message": "Hi"})

    assert fake.requests[0]["model"] == "model-from-env"
    assert client.get("/health").json()["model"] == "model-from-env"


def test_timeout_reaches_the_real_client(tmp_path):
    settings = Settings(db_path=tmp_path / "store.db", timeout=12.5)

    assert build_agent(settings).client.timeout == 12.5


def test_chat_returns_the_reply_and_the_tools_used(serve):
    client, _ = serve(
        response(tool_use("lookup_order", {"order_id": "TS10236"})),
        response(text("Va en camino.")),
    )

    result = client.post("/chat", json={"session_id": "a", "message": "TS10236"})

    assert result.status_code == 200
    assert result.json() == {
        "session_id": "a",
        "reply": "Va en camino.",
        "tools_used": ["lookup_order"],
    }


def test_sessions_are_separate_over_http(serve):
    """Issue 3 through the API."""
    client, fake = serve(response(text("Hello John")), response(text("Hello")))

    client.post("/chat", json={"session_id": "a", "message": "My name is John Sample."})
    client.post("/chat", json={"session_id": "b", "message": "Hello."})

    assert fake.requests[1]["messages"] == [{"role": "user", "content": "Hello."}]


@pytest.mark.parametrize(
    "body",
    [
        {"session_id": "a", "message": ""},
        {"session_id": "a", "message": "   \n "},
        {"session_id": "a"},
        {"message": "Hola"},
        {"session_id": "", "message": "Hola"},
        {"session_id": "a b", "message": "Hola"},
        {"session_id": "a" * 129, "message": "Hola"},
        {"session_id": "a", "message": "Hola", "session_reset": True},
    ],
)
def test_invalid_requests_are_rejected_before_the_model(serve, body):
    client, fake = serve()

    assert client.post("/chat", json=body).status_code == 422
    assert fake.requests == []


@pytest.mark.parametrize(
    ("failure", "status"),
    [
        (anthropic.APITimeoutError(request=REQUEST), 504),
        (
            anthropic.InternalServerError(
                "secret detail", response=httpx2.Response(500, request=REQUEST), body=None
            ),
            502,
        ),
        (anthropic.APIConnectionError(request=REQUEST), 502),
        (TypeError("Could not resolve authentication method"), 502),
    ],
)
def test_model_failures_become_controlled_errors(serve, failure, status):
    client, _ = serve(failure, response(text("Ya estoy")))

    failed = client.post("/chat", json={"session_id": "a", "message": "uno"})
    again = client.post("/chat", json={"session_id": "a", "message": "dos"})

    assert failed.status_code == status
    assert "secret" not in failed.text
    assert "authentication" not in failed.text
    assert again.status_code == 200


def preflight(client, origin):
    return client.options(
        "/chat",
        headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
    )


def test_cors_is_closed_by_default(serve):
    client, _ = serve()

    result = preflight(client, "https://other.example.com")
    simple = client.get("/health", headers={"Origin": "https://other.example.com"})

    assert "access-control-allow-origin" not in result.headers
    assert "access-control-allow-origin" not in simple.headers


def test_cors_allows_only_the_listed_origin(serve):
    client, _ = serve(AGENT_CORS_ORIGINS="https://shop.example.com")

    allowed = preflight(client, "https://shop.example.com")
    other = preflight(client, "https://other.example.com")

    assert allowed.headers["access-control-allow-origin"] == "https://shop.example.com"
    assert "access-control-allow-origin" not in other.headers


def ascii_environment(tmp_path, **extra):
    """A console that can only print ASCII, like a redirected legacy code page."""
    return {
        **os.environ,
        "PYTHONUTF8": "0",
        "PYTHONIOENCODING": "ascii:strict",
        "AGENT_DB_PATH": str(tmp_path / "store.db"),
        **extra,
    }


def test_server_starts_with_redirected_ascii_output(tmp_path):
    """Issue 10: startup must not fail when the output goes to a file."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    log_path = tmp_path / "server.log"

    with log_path.open("wb") as log_file:
        process = subprocess.Popen(
            [sys.executable, "-m", "techstore_agent"],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=ascii_environment(tmp_path, AGENT_PORT=str(port)),
        )
        try:
            # Generous: the first import is slow on some Windows machines.
            deadline = time.monotonic() + 120
            while True:
                assert process.poll() is None, log_path.read_text(errors="replace")
                try:
                    health = httpx2.get(f"http://127.0.0.1:{port}/health", trust_env=False)
                    break
                except httpx2.TransportError:
                    assert time.monotonic() < deadline, "the server did not start"
                    time.sleep(0.2)
        finally:
            process.terminate()
            process.wait(10)

    assert health.status_code == 200
    output = log_path.read_bytes()
    assert f"http://127.0.0.1:{port}".encode() in output
    assert output.isascii()
    assert b"Error" not in output


def test_configuration_error_is_reported_without_a_traceback(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "techstore_agent"],
        capture_output=True,
        env=ascii_environment(tmp_path, ANTHROPIC_TIMEOUT="-5"),
        timeout=120,
    )

    assert result.returncode == 2
    assert b"ANTHROPIC_TIMEOUT" in result.stderr
    assert b"Traceback" not in result.stderr
