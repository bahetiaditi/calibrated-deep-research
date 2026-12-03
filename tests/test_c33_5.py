"""C33.5: a critique the critic completed is not a degraded run.

Run 2 (3 Dec): C01, C07 and C08 each had a critic batch fail with an
exhausted chain; the critic judged the batch's halves (C28.3) and finished
every verdict — no "critic judgment failed" in the log. C37.4.1 marks a run
degraded on any exhausted-chain note, so all three were recorded as failures
with complete critiques. What must hold: a split that judges both halves
cancels its call's note; a split that fails, an error that left no note, a
re-ask that fails, and quota/stop-batch notes do not; and the scorer does
not ask the judge about failed runs.
"""
import re

import pytest

from src.config import Config
from src.eval import metrics as M
from src.graph import degraded_calls
from src.llm.provider import CHAIN_EXHAUSTED, CHAIN_RECOVERED
from src.llm.rate_limit import QuotaExhausted
from src.llm.structured import StructuredOutputError
from src.nodes.critic import Critic
from src.tracing.tracer import TraceReader, Tracer
from tests.test_critic import PID, passage, state_with

CFG = Config({})


# --- the pairing rule ----------------------------------------------------------------


def reader(tmp_path, notes):
    t = Tracer(tmp_path, trace_id="t")
    for node, name, kw in notes:
        with t.node(node):
            t.note(name, **kw)
    return TraceReader.load(t.path)


E = lambda node="critic", **kw: (node, CHAIN_EXHAUSTED, {"role": "judgment", **kw})
R = lambda node="critic": (node, CHAIN_RECOVERED, {"by": "critic_split"})


@pytest.mark.parametrize("notes,left", [
    ([E(), R()], 0),
    ([E(), E(), R(), R()], 0),                       # nested split, both recovered
    ([E(), E(), R()], 1),
    ([E(day_quota=True), R()], 1),                   # quota notes steer the batch
    ([E(stop_batch=True), R()], 1),
    ([E("synthesizer"), R()], 1),                    # another node's failure
    ([R(), E()], 1),                                 # a recovery cannot precede its failure
])
def test_each_recovery_cancels_one_plain_failure_of_its_node(tmp_path, notes, left):
    assert len(degraded_calls(reader(tmp_path, notes))) == left


# --- the critic: which failures it reports as recovered --------------------------------


class Provider:
    """Fails any batch larger than `cap` as the real provider does on an
    exhausted chain: a CHAIN_EXHAUSTED note, then the exception."""

    def __init__(self, cap, tracer, exc=QuotaExhausted):
        self.cap, self.tracer, self.exc = cap, tracer, exc
        self.batches = []

    def complete_json(self, system, user, **kw):
        indices = [int(i) for i in re.findall(r"^\[(\d+)\] ", system, flags=re.M)]
        self.batches.append(len(indices))
        if len(indices) > self.cap:
            if self.exc is QuotaExhausted:
                self.tracer.note(CHAIN_EXHAUSTED, role="judgment")
            raise self.exc("every model in the chain failed")
        return {"verdicts": [{"index": i, "verdict": "SUPPORTED", "reasoning": "ok"}
                             for i in indices]}, None


def critique(tmp_path, cap, n=8, exc=QuotaExhausted):
    t = Tracer(tmp_path, trace_id="c")
    provider = Provider(cap, t, exc)
    draft = " ".join(f"Claim number {i} about attention kernels is checkable. [{PID[1]}]"
                     for i in range(n))
    with t.node("critic"):
        report = Critic(CFG, provider=provider, tracer=t).review(
            state_with(draft, [passage(PID[1])]))
    return report, degraded_calls(TraceReader.load(t.path)), provider


def test_a_split_that_judges_both_halves_leaves_the_run_whole(tmp_path):
    report, degraded, provider = critique(tmp_path, cap=4)
    assert provider.batches == [8, 4, 4]
    assert report.error is None and len(report.findings) == 8
    assert degraded == []


def test_a_nested_split_that_recovers_leaves_the_run_whole(tmp_path):
    report, degraded, provider = critique(tmp_path, cap=2)
    assert provider.batches == [8, 4, 2, 2, 4, 2, 2]
    assert report.error is None and degraded == []


def test_a_split_that_fails_stays_degraded(tmp_path):
    report, degraded, _ = critique(tmp_path, cap=1)
    assert report.error and len(degraded) >= 1


def test_an_error_without_a_note_is_not_paired_with_another_failure(tmp_path):
    # A parse failure leaves no exhausted-chain note, so its recovery must
    # not cancel one — which here would be a real failure elsewhere.
    t = Tracer(tmp_path, trace_id="p")
    with t.node("critic"):
        t.note(CHAIN_EXHAUSTED, role="judgment")       # an earlier, unrecovered failure
    provider = Provider(4, t, exc=StructuredOutputError)
    draft = " ".join(f"Claim {i} is checkable. [{PID[1]}]" for i in range(8))
    with t.node("critic"):
        report = Critic(CFG, provider=provider, tracer=t).review(
            state_with(draft, [passage(PID[1])]))
    assert report.error is None
    assert len(degraded_calls(TraceReader.load(t.path))) == 1


# --- the scorer ----------------------------------------------------------------------


def test_failed_runs_are_graded_without_the_judge(tmp_path, monkeypatch):
    import json

    from analysis import score

    d = tmp_path / "agent" / "calibration"
    d.mkdir(parents=True)
    failed = {"id": "C07", "tier": "C", "terminal_decision": "ANSWER", "rule": "threshold",
              "infra_failures": [{"node": "critic"}], "final_report": "x"}
    (d / "C07.json").write_text(json.dumps(failed))
    asked = []
    monkeypatch.setattr(score, "judge_patiently", lambda r, *a, **k: asked.append(r["id"]))
    outcomes, _ = score.score_config("agent", "calibration", tmp_path, {"C07": {}}, {},
                                     provider=None, judge=True)
    assert asked == [] and [o.kind for o in outcomes] == ["failure"]


@pytest.mark.parametrize("record,expected", [
    ({"terminal_decision": "ANSWER", "rule": "threshold"}, False),
    ({"terminal_decision": "ANSWER", "infra_failures": [{}]}, True),
    ({"terminal_decision": None}, True),
    ({"terminal_decision": "ABSTAIN", "rule": "system_failure"}, True),
    ({"terminal_decision": None, "rule": "threshold_pending"}, False),
])
def test_is_failure_matches_grade(record, expected):
    assert M.is_failure(record) is expected
    assert (M.grade({"id": "q", "tier": "A", **record}, {}).kind == "failure") is expected
