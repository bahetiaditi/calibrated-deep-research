"""C33: the recalibration, the τ rule, the scorer, and the calibration run.

The rules are REFERENCE's "C33 pre-registration"; these tests pin each one
to an effect: a monotone map that changes no ranking, τ that meets the
target when it can and reports what it achieved when it cannot, PARTIAL that
still means "a core sub-question resolved", B3 treated exactly as the agent,
and nothing fitted on a record whose judgment is stale.
"""
import json
from pathlib import Path

import pytest

from analysis.calibrate import calibrate, choose_threshold, load_sample, verified_fraction
from analysis.score import apply_tau
from src.config import get_config
from src.eval.judge import JUDGE_VERSION
from src.sufficiency import recalibration as R
from src.sufficiency.policy import ABSTAIN, ANSWER, PARTIAL, DecisionInputs, decide
from src.sufficiency.scorer import (
    HeuristicScorer, RecalibratedScorer, RunScore, ScorerUnavailable, SubQuestionScore,
    get_scorer,
)

XS = [0.0, 0.0, 0.0, 0.33, 0.33, 0.5, 0.67, 0.67, 1.0, 1.0, 1.0, 1.0]
YS = [0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0]


# --- the recalibration ---------------------------------------------------------------


def test_the_map_is_monotone_and_keeps_the_ranking():
    m = R.fit(XS, YS, feature="x")
    assert m.b > 0
    ps = [m.predict(x) for x in XS]
    assert all(p1 <= p2 for (x1, p1), (x2, p2) in zip(zip(XS, ps), zip(XS[1:], ps[1:])) if x1 <= x2)
    assert 0 < m.predict(0.0) < m.predict(1.0) < 1


def test_one_class_cannot_be_fitted():
    with pytest.raises(R.RecalibrationError, match="all 3 labels"):
        R.fit([0.1, 0.5, 0.9], [1, 1, 1], feature="x")


def test_leave_one_out_predicts_each_point_without_it():
    """A point's held-out probability must not use its own label: flipping
    point i's label changes every LOO prediction except its own."""
    loo = R.loo_probabilities(XS, YS)
    flipped = list(YS)
    flipped[4] = 1 - flipped[4]
    loo_f = R.loo_probabilities(XS, flipped)
    assert loo[4] == pytest.approx(loo_f[4])
    assert any(abs(a - b) > 1e-6 for i, (a, b) in enumerate(zip(loo, loo_f)) if i != 4)


# --- the τ rule ---------------------------------------------------------------------


def test_tau_is_the_lowest_threshold_meeting_the_target():
    c = choose_threshold([0.2, 0.5, 0.5, 1.0, 1.0], [0, 1, 1, 1, 1], 0.10)
    assert c["threshold"] == 0.5 and c["achieved_risk"] == 0.0 and c["rule"] == "target met"
    assert c["coverage"] == 0.8


def test_an_unreachable_target_takes_the_lowest_risk_and_says_so():
    """The likely calibration case: the top bucket holds a wrong answer."""
    c = choose_threshold([0.0, 0.5, 0.5, 1.0, 1.0, 1.0], [0, 1, 0, 1, 1, 0], 0.10)
    assert c["rule"].startswith("target not reachable")
    assert c["threshold"] == 1.0 and c["achieved_risk"] == pytest.approx(1 / 3)


def test_ties_in_risk_go_to_more_coverage():
    # 0.5 answers all four (risk 1/2); 1.0 answers two (risk 1/2): a tie.
    c = choose_threshold([0.5, 0.5, 1.0, 1.0], [1, 0, 1, 0], 0.10)
    risks = {k["threshold"]: k["risk"] for k in c["candidates"]}
    assert risks[0.5] == risks[1.0] == 0.5
    assert c["threshold"] == 0.5 and c["coverage"] == 1.0


# --- the scorer -----------------------------------------------------------------------


def sub(i, resolved, kind="core"):
    return SubQuestionScore(id=f"sq{i}", text="t", status="sufficient", included=True,
                            kind=kind, resolved=resolved, p=None, features={}, verdicts=[])


def scorer_for(monkeypatch, subs, tau=0.8):
    n = sum(1 for s in subs if s.kind == "core")
    x = sum(s.resolved for s in subs if s.kind == "core") / n

    def fake(self, state):
        return RunScore(value=x, thresholds=None, kind="heuristic", calibrated=False,
                        sub_questions=subs, run_features={"fraction_resolved": x})

    monkeypatch.setattr(HeuristicScorer, "score", fake)
    recal = R.fit(XS, YS, feature="fraction_resolved")
    return RecalibratedScorer(get_config(), recal, tau), recal


def decision(run):
    return decide(DecisionInputs(score=run.value, thresholds=run.thresholds,
                                 scorer=run.kind, calibrated=run.calibrated)).terminal


def test_the_score_is_the_mapped_heuristic(monkeypatch):
    sc, recal = scorer_for(monkeypatch, [sub(1, True), sub(2, True), sub(3, False)])
    run = sc.score({})
    assert run.value == pytest.approx(recal.predict(2 / 3), abs=1e-6)
    assert run.calibrated and run.kind == "recalibrated"


def test_partial_still_means_a_core_sub_question_resolved(monkeypatch):
    tau = 0.99                                             # nothing answers
    one = scorer_for(monkeypatch, [sub(1, True), sub(2, False), sub(3, False)], tau)[0]
    assert decision(one.score({})) == PARTIAL
    none = scorer_for(monkeypatch, [sub(1, False), sub(2, False), sub(3, False)], tau)[0]
    assert decision(none.score({})) == ABSTAIN
    # a background sub-question does not make a PARTIAL (C27.8)
    bg = scorer_for(monkeypatch, [sub(1, False), sub(2, False), sub(3, True, "background")], tau)[0]
    assert decision(bg.score({})) == ABSTAIN


def test_answer_follows_tau_on_the_probability_scale(monkeypatch):
    recal = R.fit(XS, YS, feature="fraction_resolved")
    tau = recal.predict(0.67)                              # the x* = 2/3 boundary
    full = scorer_for(monkeypatch, [sub(1, True), sub(2, True), sub(3, True)], tau)[0]
    assert decision(full.score({})) == ANSWER
    half = scorer_for(monkeypatch, [sub(1, True), sub(2, False)], tau)[0]
    assert decision(half.score({})) == PARTIAL


def test_partial_never_exceeds_answer(monkeypatch):
    """One core sub-question: p(1/1) can exceed τ; the cap keeps the
    policy's invariant partial <= answer."""
    sc = scorer_for(monkeypatch, [sub(1, True)], tau=0.3)[0]
    run = sc.score({})
    assert run.thresholds.partial <= run.thresholds.answer


# --- loading ----------------------------------------------------------------------------


def cfg_with(tmp_path, mode, recal_file=True):
    path = tmp_path / "recal.json"
    if recal_file:
        R.save(path, {"model": R.fit(XS, YS, feature="fraction_resolved").to_dict(),
                      "tau_answer": 0.7})
    return get_config().with_overrides({
        "sufficiency.scorer": mode, "sufficiency.recalibration_path": str(path),
        "sufficiency.stage1_model_path": str(tmp_path / "none1"),
        "sufficiency.stage2_model_path": str(tmp_path / "none2")})


def test_calibrated_mode_loads_the_recalibration(tmp_path):
    sc = get_scorer(cfg_with(tmp_path, "calibrated"))
    assert isinstance(sc, RecalibratedScorer) and sc.tau_answer == 0.7


def test_calibrated_mode_without_any_model_still_refuses(tmp_path):
    with pytest.raises(ScorerUnavailable):
        get_scorer(cfg_with(tmp_path, "calibrated", recal_file=False))


def test_heuristic_mode_ignores_the_file(tmp_path):
    assert isinstance(get_scorer(cfg_with(tmp_path, "heuristic")), HeuristicScorer)


# --- calibrate.py, end to end ---------------------------------------------------------------


def record(qid, tier, x, *, rule="threshold", findings=(), thread=None):
    return {"id": qid, "tier": tier, "rule": rule, "score": x,
            "terminal_decision": "ANSWER", "thread_id": thread or f"agent:calibration:{qid}:a0",
            "finished_at": "t", "critic_findings": list(findings),
            "decision": {"sub_questions": []}}


def judged(rec, correct):
    j = {"judge_version": JUDGE_VERSION, "record_thread": rec["thread_id"],
         "record_finished_at": rec["finished_at"]}
    if rec["tier"] == "D":
        j["tier_d"] = {"label": "ANSWERED"}
    else:
        j["coverage_answer"] = j["coverage_delivered"] = ["PRESENT" if correct else "ABSENT"]
    return j


def build(tmp_path, spec, *, b3=True, stale=()):
    d = tmp_path / "agent" / "calibration"
    (d / "judged").mkdir(parents=True)
    b3d = tmp_path / "B3" / "calibration"
    b3d.mkdir(parents=True)
    for qid, tier, x, y, conf in spec:
        rec = record(qid, tier, x)
        (d / f"{qid}.json").write_text(json.dumps(rec))
        j = judged(rec, y)
        if qid in stale:
            j["judge_version"] = "C37"
        (d / "judged" / f"{qid}.json").write_text(json.dumps(j))
        if b3:
            (b3d / f"{qid}.json").write_text(json.dumps(
                {"id": qid, "rule": "threshold_pending", "score": conf}))


SPEC = [("A01", "A", 1.0, 1, 0.9), ("A02", "A", 1.0, 1, 0.95), ("A03", "A", 0.67, 1, 0.8),
        ("B01", "B", 0.33, 0, 0.9), ("B02", "B", 0.67, 0, 0.85), ("C01", "C", 1.0, 1, 0.7),
        ("D01", "D", 1.0, 0, 0.9), ("D02", "D", 0.0, 0, 0.6), ("D03", "D", 0.0, 0, 0.95),
        ("C02", "C", 0.5, 1, 0.75)]


def test_calibrate_writes_the_model_tau_and_b3_with_the_same_treatment(tmp_path):
    build(tmp_path, SPEC)
    rep = calibrate(tmp_path, tmp_path, target_risk=0.10)
    saved = json.loads((tmp_path / "sufficiency_recalibration.json").read_text())
    tau = json.loads((tmp_path / "B3" / "tau.json").read_text())
    m = R.Recalibration.from_dict(saved["model"])
    assert saved["tau_answer"] == pytest.approx(m.predict(saved["x_threshold"]))
    assert rep["agent"]["n"] == rep["b3"]["n"] == 10           # same questions
    assert set(tau) >= {"tau", "platt", "achieved_risk", "coverage"}
    assert rep["agent"]["model"]["c"] == rep["b3"]["model"]["c"] == R.DEFAULT_C
    assert (tmp_path / "calibration_report.md").read_text().startswith("# C33")


def test_a_stale_judgment_is_excluded_not_fitted(tmp_path):
    build(tmp_path, SPEC, stale={"A01"})
    rows, excluded = load_sample(tmp_path)
    assert "A01" in excluded["not_judged"] and "A01" not in [r["id"] for r in rows]


def test_hard_rule_records_never_enter_the_fit(tmp_path):
    build(tmp_path, SPEC)
    d = tmp_path / "agent" / "calibration"
    (d / "D1-02.json").write_text(json.dumps(record("D1-02", "D", None, rule="premise_refuted")))
    rows, excluded = load_sample(tmp_path)
    assert excluded["hard_rule"] == ["D1-02"] and len(rows) == 10


def test_labels_come_from_the_judge_and_tier_d_is_never_correct(tmp_path):
    build(tmp_path, SPEC)
    rows, _ = load_sample(tmp_path)
    ys = {r["id"]: r["y"] for r in rows}
    assert ys["A01"] == 1 and ys["B01"] == 0 and ys["D01"] == 0


def test_verified_fraction_counts_uncited_claims():
    f = [{"verdict": "SUPPORTED"}, {"verdict": "UNSUPPORTED"}, {"verdict": "UNSUPPORTED"}]
    assert verified_fraction({"critic_findings": f}) == pytest.approx(1 / 3)
    assert verified_fraction({"critic_findings": []}) == 0.0


def test_dry_run_writes_nothing(tmp_path):
    build(tmp_path, SPEC)
    calibrate(tmp_path, tmp_path, target_risk=0.10, write=False)
    assert not (tmp_path / "sufficiency_recalibration.json").exists()
    assert not (tmp_path / "B3" / "tau.json").exists()


# --- B3 at scoring time ---------------------------------------------------------------------


def test_b3_decides_on_raw_confidence_and_is_scored_on_the_recalibrated_scale(tmp_path):
    (tmp_path / "tau.json").write_text(json.dumps({"tau": 0.8, "platt": {"a": -2.0, "b": 3.0}}))
    recs = [{"id": "A01", "rule": "threshold_pending", "score": 0.9},
            {"id": "A02", "rule": "threshold_pending", "score": 0.7}]
    assert apply_tau(recs, tmp_path / "tau.json")
    assert [r["terminal_decision"] for r in recs] == ["ANSWER", "ABSTAIN"]
    assert recs[0]["score_raw"] == 0.9
    assert recs[0]["score"] == pytest.approx(1 / (1 + 2.718281828 ** -(-2.0 + 3.0 * 0.9)), rel=1e-6)
