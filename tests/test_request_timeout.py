"""C37.6: a request the server stops answering ends, and is retried.

Live (2 Dec): `analysis.score` blocked in a Gemini socket read until it was
interrupted, twice. The client had no timeout. Here a local server accepts
the connection and never answers — the same hang — and the call must end
within the timeout as an error `classify` retries.
"""
import socket
import threading
import time

import pytest

from src.llm.provider import (
    DEFAULT_REQUEST_TIMEOUT_S, GeminiBackend, GroqBackend, LLMProvider, classify,
)


@pytest.fixture
def silent_server():
    """Accepts connections, reads, never writes."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(5)
    held, stop = [], threading.Event()

    def serve():
        srv.settimeout(0.2)
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
                held.append(conn)
            except OSError:
                continue

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.getsockname()[1]}/"
    stop.set()
    for c in held:
        c.close()
    srv.close()


class Spec:
    model = "gemini-3.1-flash-lite"
    supports_system_instruction = True
    supports_json_mode = True
    thinking_budget = None


def call_with_deadline(fn, deadline_s):
    """Run fn in a thread; a missing timeout fails the test instead of
    hanging the suite, which is the bug being tested."""
    box = {}

    def target():
        start = time.monotonic()
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            box["exc"] = exc
        box["elapsed"] = time.monotonic() - start

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(deadline_s)
    assert not t.is_alive(), f"still blocked after {deadline_s}s: no timeout applied"
    return box


def test_a_silent_gemini_server_times_out_and_is_retryable(silent_server):
    backend = GeminiBackend(api_key="test", timeout_s=1.0, base_url=silent_server)
    box = call_with_deadline(lambda: backend.complete(Spec(), "s", "u", 0.0, 16, True), 8)
    assert "exc" in box and box["elapsed"] < 6
    assert classify(box["exc"], [500, 502, 503, 504]) == "retry"


def test_one_attempt_per_call(silent_server):
    """A guard on the SDK, not on this code: google-genai 1.x already makes
    one attempt when told nothing, and the backend says so explicitly. If a
    future SDK retried timeouts by default, this would take a multiple of
    the timeout and fail."""
    backend = GeminiBackend(api_key="test", timeout_s=1.0, base_url=silent_server)
    box = call_with_deadline(lambda: backend.complete(Spec(), "s", "u", 0.0, 16, True), 8)
    assert box["elapsed"] < 2.5


def test_the_timeout_comes_from_config(monkeypatch, tmp_path):
    from src.config import get_config

    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    monkeypatch.setenv("GROQ_API_KEY", "x")
    cfg = get_config().with_overrides({"llm.request_timeout_s": 7,
                                       "llm.quota_ledger_path": str(tmp_path / "q.json"),
                                       "llm.cache.enabled": False})
    provider = LLMProvider(cfg)
    gem, groq = provider._backend("gemini"), provider._backend("groq")
    assert gem._client._api_client._http_options.timeout == 7000
    assert groq._client.timeout == 7 and groq._client.max_retries == 0


def test_the_default_is_finite():
    assert 0 < DEFAULT_REQUEST_TIMEOUT_S < 600
    assert GroqBackend(api_key="x")._client.timeout == DEFAULT_REQUEST_TIMEOUT_S
