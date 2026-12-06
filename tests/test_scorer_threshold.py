"""C38.2: the registered scorer at its own threshold.

τ_answer is p at the registered x threshold (x = 1.0 in run 2), computed by
the same predict(). Rounding the score and the thresholds to 6 places
separately broke the boundary: with one core sub-question p(1/1) = τ rounded
up past τ and the policy refused partial > answer (six test runs crashed,
4 Dec); rounded down, a run exactly at the threshold would have lost its
ANSWER. What must hold: no crash for any plan size; a run at the threshold
answers whichever way τ's 7th decimal falls; and wherever the old code
produced a decision (two or more core sub-questions), the decision is the
same, so the test records completed before the fix stand.
"""
import pytest

from src.config import get_config
from src.sufficiency import recalibration as R
from src.sufficiency.policy import ABSTAIN, ANSWER, PARTIAL, DecisionInputs, Thresholds, decide
from src.sufficiency.scorer import HeuristicScorer, RecalibratedScorer, RunScore, SubQuestionScore

RUN2 = R.Recalibration(feature="fraction_resolved", a=-0.003, b=0.827)   # C33, run 2 (rounded)


def subs(n, k):
    return [SubQuestionScore(id=f"sq{i}", text="t", status="sufficient", included=True,
                             kind="core", resolved=i < k, p=None, features={}, verdicts=[])
            for i in range(n)]


def scored(monkeypatch, recal, n, k):
    s = subs(n, k)

    def fake(self, state):
        return RunScore(value=k / n, thresholds=None, kind="heuristic", calibrated=False,
                        sub_questions=s, run_features={"fraction_resolved": k / n})

    monkeypatch.setattr(HeuristicScorer, "score", fake)
    return RecalibratedScorer(get_config(), recal, recal.predict(1.0)).score({})


def terminal(run):
    return decide(DecisionInputs(score=run.value, thresholds=run.thresholds,
                                 scorer=run.kind, calibrated=True)).terminal


def seventh(p):
    return int(p * 1e7) % 10


def recal_rounding(up: bool):
    """A fitted-looking map whose τ = p(1.0) rounds up (or down) at 6 places."""
    for i in range(2000):
        r = R.Recalibration(feature="fraction_resolved", a=-0.003, b=0.827 + i * 1e-6)
        if (seventh(r.predict(1.0)) >= 5) == up:
            return r
    raise AssertionError("no such map")


@pytest.mark.parametrize("up", [True, False])
def test_a_one_question_plan_at_the_threshold_answers(monkeypatch, up):
    recal = recal_rounding(up)
    assert terminal(scored(monkeypatch, recal, 1, 1)) == ANSWER
    assert terminal(scored(monkeypatch, recal, 1, 0)) == ABSTAIN


@pytest.mark.parametrize("up", [True, False])
def test_every_plan_size_at_the_threshold_answers(monkeypatch, up):
    recal = recal_rounding(up)
    for n in range(1, 9):
        assert terminal(scored(monkeypatch, recal, n, n)) == ANSWER


def old_decision(recal, n, k):
    """The pre-fix computation, kept here to show what it decided."""
    tau = recal.predict(1.0)
    p = recal.predict(k / n)
    partial = min(recal.predict(1.0 / n), tau)
    t = Thresholds(answer=tau, partial=round(partial, 6))      # raised for n == 1
    return decide(DecisionInputs(score=round(p, 6), thresholds=t, scorer="recalibrated",
                                 calibrated=True)).terminal


def test_decisions_are_unchanged_wherever_the_old_code_decided(monkeypatch):
    for recal in (RUN2, recal_rounding(True)):
        for n in range(2, 9):
            for k in range(n + 1):
                assert terminal(scored(monkeypatch, recal, n, k)) == old_decision(recal, n, k), (n, k)


def test_the_old_code_crashed_on_every_one_question_plan_when_tau_rounds_up():
    with pytest.raises(ValueError, match="partial <= answer"):
        old_decision(recal_rounding(True), 1, 0)


def test_partial_still_needs_a_resolved_core_question(monkeypatch):
    assert terminal(scored(monkeypatch, RUN2, 3, 1)) == PARTIAL
    assert terminal(scored(monkeypatch, RUN2, 3, 0)) == ABSTAIN
