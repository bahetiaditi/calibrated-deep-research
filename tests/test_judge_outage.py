"""C33.3: a judge outage waits instead of crashing; a partial calibration
set is not fitted.

Live (2 Dec, DeepInfra run 2): Gemini answered 503 "high demand" three
times in ~6 s and the whole scoring run ended; and `calibrate` fitted on 17
questions with two failed runs (B09, C08) silently left out.
"""
import json

import pytest

import analysis.score as S
from analysis.calibrate import calibrate
from src.llm.rate_limit import QuotaExhausted
from tests.test_recalibration import SPEC, build


def test_the_judge_is_waited_for_and_then_answers(monkeypatch):
    calls, slept = [], []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) < 3:
            raise QuotaExhausted("503 UNAVAILABLE high demand")
        return {"ok": True}

    monkeypatch.setattr(S, "judge_record", flaky)
    out = S.judge_patiently({"id": "A03"}, {}, None, {}, None, waits=(1, 2, 3),
                            sleep=slept.append)
    assert out == {"ok": True} and slept == [1, 2]


def test_a_judge_that_stays_down_leaves_the_record_unjudged_not_a_crash(monkeypatch):
    def down(*a, **k):
        raise QuotaExhausted("503")

    monkeypatch.setattr(S, "judge_record", down)
    slept = []
    assert S.judge_patiently({"id": "A03"}, {}, None, {}, None, waits=(1, 1),
                             sleep=slept.append) is None
    assert slept == [1, 1]


def test_scoring_skips_the_unjudged_record_and_lists_it(tmp_path, monkeypatch):
    build(tmp_path, SPEC[:3])
    jd = tmp_path / "agent" / "calibration" / "judged"
    for p in jd.glob("A02.json"):
        p.unlink()                                       # A02 needs judging
    monkeypatch.setattr(S, "judge_patiently", lambda *a, **k: None)
    monkeypatch.setattr(S, "UNAVAILABLE", [])
    qs = {q: {"question": "q", "gold_claims": []} for q in ("A01", "A02", "A03")}
    outs, _ = S.score_config("agent", "calibration", tmp_path, qs, {}, object(), judge=True)
    assert [o.id for o in outs] == ["A01", "A03"] and S.UNAVAILABLE == ["agent/A02"]


def test_calibrate_refuses_a_set_with_a_failed_run(tmp_path):
    build(tmp_path, SPEC)
    d = tmp_path / "agent" / "calibration"
    r = json.loads((d / "A01.json").read_text())
    r["infra_failures"] = [{"node": "critic", "day_quota": False}]
    (d / "A01.json").write_text(json.dumps(r))
    with pytest.raises(SystemExit, match="incomplete — failure: A01"):
        calibrate(tmp_path, tmp_path, target_risk=0.10)
    assert not (tmp_path / "sufficiency_recalibration.json").exists()


def test_calibrate_refuses_a_set_with_a_missing_judgment(tmp_path):
    build(tmp_path, SPEC)
    (tmp_path / "agent" / "calibration" / "judged" / "B01.json").unlink()
    with pytest.raises(SystemExit, match="not_judged: B01"):
        calibrate(tmp_path, tmp_path, target_risk=0.10)


def test_allow_incomplete_looks_but_never_writes(tmp_path):
    build(tmp_path, SPEC)
    (tmp_path / "agent" / "calibration" / "judged" / "B01.json").unlink()
    rep = calibrate(tmp_path, tmp_path, target_risk=0.10, write=False, allow_incomplete=True)
    assert rep["excluded"]["not_judged"] == ["B01"]
    assert not (tmp_path / "sufficiency_recalibration.json").exists()


def test_the_cli_flag_never_writes(tmp_path, monkeypatch):
    import analysis.calibrate as C

    build(tmp_path, SPEC)
    (tmp_path / "agent" / "calibration" / "judged" / "B01.json").unlink()
    monkeypatch.setattr(C, "RESULTS", tmp_path)
    assert C.main(["--out", str(tmp_path), "--allow-incomplete"]) == 0
    assert not (tmp_path / "sufficiency_recalibration.json").exists()
    assert not (tmp_path / "calibration_report.md").exists()
