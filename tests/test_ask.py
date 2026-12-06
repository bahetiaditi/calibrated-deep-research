"""ask.py: the evaluated configuration, readable setup errors, the summary."""
from types import SimpleNamespace

import pytest

import ask
from src.eval.configs import EVAL_PINS


class FakeBudget:
    def to_state(self):
        return {"llm_calls_used": 13}


def fake_result(question):
    return SimpleNamespace(
        state={"question": question, "terminal_decision": "PARTIAL",
               "decision": {"rule": "threshold", "score": 0.6},
               "final_report": "# q\n\nreport body"},
        budget=FakeBudget(), trace_path="data/asks/traces/t.jsonl",
        error=None, degraded=[])


def test_config_is_the_evaluated_one_writing_to_data_asks():
    cfg = ask.ask_config()
    for key, value in EVAL_PINS.items():
        assert cfg.get(key) == value
    assert cfg.get("sufficiency.scorer") == "calibrated"
    for key in ("run.trace_dir", "run.checkpoint_db", "llm.cache.dir"):
        assert "data/asks" in str(cfg.get(key)).replace("\\", "/")


def test_ask_runs_the_frozen_components_and_summarises():
    seen = {}

    def run_fn(question, *, components, config):
        seen.update(question=question, components=components, config=config)
        return fake_result(question)

    s = ask.ask("  Why X?  ", run_fn=run_fn, components_factory=lambda cfg: "COMPONENTS")
    assert seen["question"] == "Why X?"
    assert seen["components"] == "COMPONENTS"
    assert seen["config"].get("sufficiency.scorer") == "calibrated"
    assert s["decision"] == "PARTIAL" and s["rule"] == "threshold"
    assert s["llm_calls"] == 13 and s["degraded"] == 0 and s["error"] is None
    assert s["report"].endswith("report body")


def test_empty_question_is_refused():
    with pytest.raises(ValueError):
        ask.ask("   ", run_fn=lambda *a, **k: None, components_factory=lambda c: None)


def test_missing_key_is_reported_with_the_fix(monkeypatch):
    import src.config
    monkeypatch.setattr(src.config, "_dotenv_loaded", True)   # ignore any real .env
    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    with pytest.raises(ask.NotReady, match="DEEPINFRA_API_KEY"):
        ask.preflight(ask.ask_config())


def test_key_in_dotenv_is_found(monkeypatch, tmp_path):
    """The key lives in .env, not the shell; the check must load .env first."""
    import src.config
    (tmp_path / ".env").write_text("DEEPINFRA_API_KEY=from-dotenv\n")
    monkeypatch.setattr(src.config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(src.config, "_dotenv_loaded", False)
    monkeypatch.setenv("DEEPINFRA_API_KEY", "")   # records the original, so teardown
    monkeypatch.delenv("DEEPINFRA_API_KEY")       # removes what load_dotenv sets
    (tmp_path / "idx" / ask.FROZEN_COLLECTION).mkdir(parents=True)
    cfg = ask.ask_config().with_overrides({"retrieval.store.path": str(tmp_path / "idx")})
    ask.preflight(cfg)   # no NotReady


def test_missing_index_is_reported_with_the_fix(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPINFRA_API_KEY", "x")
    cfg = ask.ask_config().with_overrides({"retrieval.store.path": str(tmp_path / "nowhere")})
    with pytest.raises(ask.NotReady, match="corpus_snapshot restore"):
        ask.preflight(cfg)


def test_main_exits_2_when_not_ready(monkeypatch, capsys):
    def not_ready(question):
        raise ask.NotReady("missing DEEPINFRA_API_KEY")
    monkeypatch.setattr(ask, "ask", not_ready)
    assert ask.main(["Why", "X?"]) == 2
    assert "not ready" in capsys.readouterr().err


def test_main_prints_report_and_footer(monkeypatch, capsys):
    monkeypatch.setattr(ask, "ask", lambda q: ask.summarise(fake_result(q), 42.0))
    assert ask.main(["Why X?"]) == 0
    out = capsys.readouterr().out
    assert "report body" in out
    assert "PARTIAL (rule: threshold)" in out and "13 LLM calls" in out
