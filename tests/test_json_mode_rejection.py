"""C33.4: a JSON-mode answer that is not JSON gets Groq's second chance on DeepInfra.

Groq rejects invalid JSON-mode output server side (400 json_validate_failed)
and the provider retries once without enforcement; DeepInfra returned the
cut-off text with a 200, so its truncated calls never got that retry. What
must hold: invalid or empty JSON-mode output is rejected and classified as
Groq's error is; valid JSON and non-JSON-mode calls pass untouched; and
through the provider, the rejected call is followed by one plain call on the
same model whose answer is used, even when that answer is still cut off.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src.config import get_config
from src.eval.configs import EVAL_PINS
from src.llm.provider import (
    DeepInfraBackend, DeepInfraJSONRejected, LLMProvider, ModelSpec, Role, classify,
)
from src.llm.rate_limit import QuotaExhausted

RETRY = [500, 502, 503, 504]


def answer(content, finish="stop"):
    return {"choices": [{"message": {"content": content, "reasoning_content": "R"},
                         "finish_reason": finish}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 2048}}


@pytest.fixture
def deepinfra():
    """Answers each POST with the next body in `replies`; records requests."""
    seen, replies = [], []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers["Content-Length"])
            seen.append(json.loads(self.rfile.read(n)))
            body = replies.pop(0)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1/openai", seen, replies
    srv.shutdown()


def spec120(**over):
    base = dict(provider="deepinfra", model="openai/gpt-oss-120b", limits=None,
                max_output_tokens=2048, reasoning_effort="medium", supports_json_mode=True)
    return ModelSpec(**{**base, **over})


TRUNCATED = '{"verdicts": [{"i": 1, "label": "SUPPORTED"}, {"i": 2, "lab'


@pytest.mark.parametrize("content", [TRUNCATED, "", "   "])
def test_invalid_json_mode_output_is_rejected_as_groq_rejects_it(deepinfra, content):
    url, _, replies = deepinfra
    replies.append(answer(content, "length"))
    with pytest.raises(DeepInfraJSONRejected) as info:
        DeepInfraBackend(api_key="k", base_url=url).complete(spec120(), "s", "u", 0.0, 2048, True)
    assert classify(info.value, RETRY) == "retry_plain"
    assert "finish_reason=length" in str(info.value)


def test_valid_json_passes(deepinfra):
    url, _, replies = deepinfra
    replies.append(answer('{"verdicts": []}'))
    text, _, _ = DeepInfraBackend(api_key="k", base_url=url).complete(
        spec120(), "s", "u", 0.0, 2048, True)
    assert text == '{"verdicts": []}'


@pytest.mark.parametrize("json_mode,spec_json", [(False, True), (True, False)])
def test_no_check_when_json_was_not_enforced(deepinfra, json_mode, spec_json):
    url, _, replies = deepinfra
    replies.append(answer(TRUNCATED, "length"))
    text, _, _ = DeepInfraBackend(api_key="k", base_url=url).complete(
        spec120(supports_json_mode=spec_json), "s", "u", 0.0, 2048, json_mode)
    assert text == TRUNCATED


# --- through the provider: one plain retry on the same (pinned) model ----------------


def provider(tmp_path, url):
    cfg = get_config().with_overrides({**EVAL_PINS,
                                       "llm.quota_ledger_path": str(tmp_path / "q.json"),
                                       "llm.cache.dir": str(tmp_path / "cache")})
    backend = DeepInfraBackend(api_key="k", base_url=url)
    return LLMProvider(cfg, backends={"deepinfra": backend, "groq": backend},
                       sleep=lambda s: None)


def test_a_rejected_call_is_retried_once_without_enforcement(tmp_path, deepinfra):
    url, seen, replies = deepinfra
    replies += [answer(TRUNCATED, "length"), answer('{"verdicts": [1]}')]
    out = provider(tmp_path, url).complete("s", "u", role=Role.JUDGMENT, json_mode=True)
    assert out.text == '{"verdicts": [1]}' and out.attempts == 2
    first, second = seen
    assert first["model"] == second["model"] == "openai/gpt-oss-120b"
    assert first["response_format"] == {"type": "json_object"}
    assert "response_format" not in second


def test_a_retry_that_is_still_cut_off_goes_to_the_repair_layer(tmp_path, deepinfra):
    # As on Groq: the plain attempt is not validated; the caller's repair
    # (extract_json, C3) and the critic's re-asks (C37.4) deal with it.
    url, seen, replies = deepinfra
    replies += [answer(TRUNCATED, "length"), answer(TRUNCATED, "length")]
    out = provider(tmp_path, url).complete("s", "u2", role=Role.JUDGMENT, json_mode=True)
    assert out.text == TRUNCATED and len(seen) == 2


def test_an_empty_retry_still_fails_the_call(tmp_path, deepinfra):
    url, seen, replies = deepinfra
    replies += [answer("", "length"), answer("", "length")]
    # The chain ends as any exhausted chain does (the node degrades, the
    # run records an infra failure, C37.4.1), after both attempts.
    with pytest.raises(QuotaExhausted) as info:
        provider(tmp_path, url).complete("s", "u3", role=Role.JUDGMENT, json_mode=True)
    assert len(seen) == 2
    assert "json_validate_failed" in str(info.value) and "empty response" in str(info.value)


# --- the prompt cache: first-pass DeepInfra truncations are not replayed ---------------


def cached(prov, user, text, json_mode):
    from src.llm.cache import CachedResponse, PromptCache
    spec = prov.chains[Role.JUDGMENT][0]
    key = PromptCache.make_key(model=spec.key, system="s", user=user, temperature=0.0,
                               max_output_tokens=spec.max_output_tokens, json_mode=json_mode)
    prov.cache.put(key, CachedResponse(text=text, model=spec.model, provider="deepinfra",
                                       prompt_tokens=1, completion_tokens=1, total_tokens=2,
                                       created_at="t"))


def test_a_cached_json_mode_truncation_is_a_miss(tmp_path, deepinfra):
    url, seen, replies = deepinfra
    prov = provider(tmp_path, url)
    cached(prov, "c1", TRUNCATED, json_mode=True)
    replies.append(answer('{"fresh": 1}'))
    out = prov.complete("s", "c1", role=Role.JUDGMENT, json_mode=True, temperature=0.0)
    assert out.text == '{"fresh": 1}' and not out.from_cache and len(seen) == 1


@pytest.mark.parametrize("text,json_mode", [('{"old": 1}', True), (TRUNCATED, False)])
def test_other_cached_entries_are_still_served(tmp_path, deepinfra, text, json_mode):
    url, seen, _ = deepinfra
    prov = provider(tmp_path, url)
    cached(prov, "c2", text, json_mode=json_mode)
    out = prov.complete("s", "c2", role=Role.JUDGMENT, json_mode=json_mode, temperature=0.0)
    assert out.text == text and out.from_cache and seen == []
