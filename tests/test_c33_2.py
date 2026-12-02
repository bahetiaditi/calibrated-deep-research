"""C33.2: one provider for calibration and test (DeepInfra).

What must hold for the switch to be a change of HOST and not of SYSTEM:
the request mirrors Groq's; the prompt budget is the one the calibrated
system had; a DeepInfra call is never answered from Groq's cache or charged
to Groq's quota; failures that repeat on every call stop the batch; and the
calibration split is decided by the heuristic whatever files exist.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from scripts.archive_run import archive
from src.config import get_config
from src.eval.configs import EVAL_PINS
from src.eval.runner import _is_quota, eval_config
from src.llm.cache import PromptCache
from src.llm.provider import (
    DeepInfraBackend, DeepInfraConnectionError, DeepInfraHTTPError, LLMProvider, ModelSpec,
    ProviderError, Role, classify,
)
from tests.test_provider import FakeBackend

RETRY = [500, 502, 503, 504]


# --- a local DeepInfra --------------------------------------------------------------


@pytest.fixture
def deepinfra():
    """Records each request; answers from `reply` (status, body)."""
    seen, reply = [], {"status": 200, "body": {
        "choices": [{"message": {"content": '{"ok": true}',
                                 "reasoning_content": "LONG HIDDEN REASONING"}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30}}}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers["Content-Length"])
            seen.append({"path": self.path, "auth": self.headers.get("Authorization"),
                         "body": json.loads(self.rfile.read(n))})
            self.send_response(reply["status"])
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(reply["body"]).encode())

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1/openai", seen, reply
    srv.shutdown()


def spec120(**over):
    base = dict(provider="deepinfra", model="openai/gpt-oss-120b", limits=None,
                max_output_tokens=2048, reasoning_effort="medium")
    return ModelSpec(**{**base, **over})


def test_the_request_mirrors_groq_and_only_the_answer_comes_back(deepinfra):
    url, seen, _ = deepinfra
    b = DeepInfraBackend(api_key="k", timeout_s=5, base_url=url)
    text, p, c = b.complete(spec120(), "SYS", "USER", 0.0, 2048, True)
    assert text == '{"ok": true}' and (p, c) == (120, 30)      # reasoning dropped
    (req,) = seen
    assert req["path"] == "/v1/openai/chat/completions" and req["auth"] == "Bearer k"
    assert req["body"] == {
        "model": "openai/gpt-oss-120b",
        "messages": [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}],
        "temperature": 0.0, "max_tokens": 2048, "reasoning_effort": "medium",
        "response_format": {"type": "json_object"}}


def test_no_json_mode_when_the_spec_has_none(deepinfra):
    url, seen, _ = deepinfra
    DeepInfraBackend(api_key="k", base_url=url).complete(
        spec120(supports_json_mode=False), "s", "u", 0.0, 64, True)
    assert "response_format" not in seen[0]["body"]


@pytest.mark.parametrize("status,expected", [(429, "wait"), (500, "retry"), (503, "retry"),
                                             (401, "fatal"), (402, "fatal")])
def test_errors_classify_as_the_provider_expects(deepinfra, status, expected):
    url, _, reply = deepinfra
    reply.update(status=status, body={"error": "x"})
    with pytest.raises(DeepInfraHTTPError) as info:
        DeepInfraBackend(api_key="k", base_url=url).complete(spec120(), "s", "u", 0.0, 64, False)
    assert classify(info.value, RETRY) == expected


def test_a_refused_connection_is_retried():
    b = DeepInfraBackend(api_key="k", timeout_s=2, base_url="http://127.0.0.1:9/v1/openai")
    with pytest.raises(DeepInfraConnectionError) as info:
        b.complete(spec120(), "s", "u", 0.0, 64, False)
    assert classify(info.value, RETRY) == "retry"


# --- identity: cache, ledger, pins ---------------------------------------------------


def test_keys_keep_groq_and_gemini_names_and_prefix_others():
    assert ModelSpec("groq", "openai/gpt-oss-120b", None).key == "openai/gpt-oss-120b"
    assert ModelSpec("gemini", "gemma-4-31b-it", None).key == "gemma-4-31b-it"
    assert spec120().key == "deepinfra:openai/gpt-oss-120b"


def eval_provider(tmp_path, backends):
    cfg = get_config().with_overrides({**EVAL_PINS,
                                       "llm.quota_ledger_path": str(tmp_path / "q.json"),
                                       "llm.cache.dir": str(tmp_path / "cache")})
    return LLMProvider(cfg, backends=backends, sleep=lambda s: None)


def test_the_eval_pins_deepinfra_and_the_budget_is_groq_free_tiers(tmp_path):
    prov = eval_provider(tmp_path, {"groq": FakeBackend("groq"),
                                    "deepinfra": FakeBackend("deepinfra")})
    assert [s.key for s in prov.chains[Role.JUDGMENT]] == ["deepinfra:openai/gpt-oss-120b"]
    assert [s.key for s in prov.chains[Role.MECHANICAL]] == ["deepinfra:openai/gpt-oss-20b"]
    # The pinned budgets must equal what the calibrated Groq specs derived.
    groq = {(r["model"], role): r for role in ("judgment", "mechanical")
            for r in get_config().get(f"llm.roles.{role}") if r["provider"] == "groq"}
    j = groq[("openai/gpt-oss-120b", "judgment")]
    m = groq[("openai/gpt-oss-20b", "mechanical")]
    assert prov.prompt_token_budget(Role.JUDGMENT) == j["limits"]["tpm"] - j["max_output_tokens"]
    assert prov.prompt_token_budget(Role.MECHANICAL) == m["limits"]["tpm"] - m["max_output_tokens"]


def test_a_bare_pin_still_means_groq():
    cfg = get_config().with_overrides({"llm.pin.judgment": "openai/gpt-oss-120b"})
    prov = LLMProvider(cfg, backends={"groq": FakeBackend()})
    assert prov.chains[Role.JUDGMENT][0].provider == "groq"


def test_a_deepinfra_call_is_never_answered_from_groqs_cache(tmp_path):
    groq_fake, di_fake = FakeBackend("groq"), FakeBackend("deepinfra")
    prov = eval_provider(tmp_path, {"groq": groq_fake, "deepinfra": di_fake})
    spec = prov.chains[Role.JUDGMENT][0]
    groq_key = PromptCache.make_key(model="openai/gpt-oss-120b", system="s", user="u",
                                    temperature=0.0, max_output_tokens=spec.max_output_tokens,
                                    json_mode=False)
    from src.llm.cache import CachedResponse
    prov.cache.put(groq_key, CachedResponse(text="GROQ ANSWER", model="openai/gpt-oss-120b",
                                            provider="groq", prompt_tokens=1,
                                            completion_tokens=1, total_tokens=2,
                                            created_at="t"))
    out = prov.complete("s", "u", role=Role.JUDGMENT)
    assert out.text != "GROQ ANSWER" and len(di_fake.calls) == 1 and out.provider == "deepinfra"


def test_deepinfra_spend_is_not_charged_to_groqs_quota(tmp_path):
    prov = eval_provider(tmp_path, {"groq": FakeBackend(), "deepinfra": FakeBackend("deepinfra")})
    prov.complete("s", "u2", role=Role.JUDGMENT)
    assert prov.ledger.remaining_tokens_today("openai/gpt-oss-120b") == 200000


# --- failures that repeat on every call -------------------------------------------------


class Notes:
    def __init__(self):
        self.notes = []

    def note(self, name, **kw):
        self.notes.append((name, kw))

    def llm_call(self, **kw):
        pass


def test_an_out_of_credit_error_leaves_a_note_that_stops_the_batch(tmp_path):
    err = DeepInfraHTTPError(402, "insufficient balance")
    prov = eval_provider(tmp_path, {"groq": FakeBackend(),
                                    "deepinfra": FakeBackend("deepinfra", script=[err])})
    prov.tracer = Notes()
    with pytest.raises(ProviderError):
        prov.complete("s", "u3", role=Role.JUDGMENT)
    (name, kw), = prov.tracer.notes
    assert name == "llm_chain_exhausted" and kw["stop_batch"] is True
    record = {"infra_failures": [{"node": "critic", "day_quota": False, "stop_batch": True}]}
    assert _is_quota(record)


def test_a_prompt_specific_400_fails_the_question_not_the_batch(tmp_path):
    from tests.test_provider import FakeStatusError
    prov = eval_provider(tmp_path, {"groq": FakeBackend(),
                                    "deepinfra": FakeBackend("deepinfra",
                                                             script=[FakeStatusError(400)])})
    prov.tracer = Notes()
    with pytest.raises(ProviderError):
        prov.complete("s", "u4", role=Role.JUDGMENT)
    assert prov.tracer.notes[0][1]["stop_batch"] is False


# --- calibration is decided by the heuristic; archiving ----------------------------------


def test_calibration_is_heuristic_and_test_is_calibrated(tmp_path):
    base = get_config()
    assert eval_config(base, "agent", "calibration", tmp_path).get("sufficiency.scorer") == "heuristic"
    assert eval_config(base, "agent", "test", tmp_path).get("sufficiency.scorer") == "calibrated"


def test_archiving_moves_records_artefacts_and_checkpoints_and_refuses_to_overwrite(tmp_path):
    ev = tmp_path / "eval"
    for p in ("agent/calibration/A03.json", "B3/tau.json", "AV/policy.json",
              "_live/B2/calibration/D1-02.json", "checkpoints.sqlite", "checkpoints.sqlite-wal",
              "agent/test/A01.json"):
        (ev / p).parent.mkdir(parents=True, exist_ok=True)
        (ev / p).write_text("{}")
    (tmp_path / "sufficiency_recalibration.json").write_text("{}")
    moved = archive("run1", "calibration", tmp_path, reason="provider switch")
    dest = tmp_path / "archive" / "run1"
    assert (dest / "eval" / "agent" / "calibration" / "A03.json").exists()
    assert (dest / "eval" / "checkpoints.sqlite-wal").exists()
    assert (dest / "sufficiency_recalibration.json").exists()
    assert not (ev / "agent" / "calibration").exists() and not (ev / "checkpoints.sqlite").exists()
    assert (ev / "agent" / "test" / "A01.json").exists()          # other split untouched
    assert "provider switch" in (dest / "ARCHIVED.md").read_text()
    assert len(moved) == 7
    with pytest.raises(SystemExit, match="refused"):
        archive("run1", "calibration", tmp_path)
