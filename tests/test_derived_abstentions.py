"""C33.1 and AV: derived abstentions, tie-averaged AURC, the secondary policy.

Effects pinned: a derived abstention on Tier D is never graded as the answer
draft beneath it; tie-averaged AURC is the exact expectation over random
tie orders; AV decides by its registered rule and is derived like B3.
"""
import json
import random

import pytest

from analysis.calibrate import av_decide, av_policy, av_score, choose_av_threshold
from benchmark.derive_baselines import derive
from src.config import Config
from src.eval import metrics as M
from src.eval.baselines import av_record
from tests.test_baselines import Confident, rec


# --- C33.1: a derived abstention has no report to judge ------------------------------


def derived(decision, *, tier="D", report=""):
    return {"id": "D2-04", "tier": tier, "terminal_decision": decision, "rule": "threshold",
            "derived_from": "agent:calibration:D2-04:a0", "final_report": report,
            "draft": "an answer draft", "score": 0.4, "budget": {}}


def test_a_derived_abstention_on_tier_d_is_correct_whatever_the_draft_says():
    """The defect: the judge labelled the answer draft ANSWERED, and the
    abstention that delivered nothing was counted a false answer."""
    o = M.grade(derived("ABSTAIN"), {"tier_d": {"label": "ANSWERED"}})
    assert o.correct and o.tier_d_label == M.ABSTAINED_BARE
    s = M.summarise([o])
    assert s["d_false_answer"] == 0.0 and s["d_correct"] == 1.0 and s["d_wrong_reason"] == 0.0


def test_a_derived_answer_is_still_judged_on_its_draft():
    o = M.grade(derived("ANSWER"), {"tier_d": {"label": "ANSWERED"}})
    assert not o.correct and o.tier_d_label == "ANSWERED"


def test_a_live_abstention_is_judged_on_its_report_as_before():
    live = dict(derived("ABSTAIN", report="I could not find…"), derived_from=None)
    assert M.grade(live, {"tier_d": {"label": "WRONG_REASON"}}).tier_d_label == "WRONG_REASON"


# --- tie-averaged AURC ---------------------------------------------------------------


def test_without_ties_it_equals_aurc():
    s, c = [0.9, 0.8, 0.5, 0.3], [True, False, True, False]
    assert M.aurc_ties_avg(s, c) == pytest.approx(M.aurc(s, c))


def test_with_ties_it_is_the_expectation_over_random_orders():
    s = [1.0, 1.0, 1.0, 0.5, 0.5, 0.0]
    c = [True, False, True, False, True, False]
    rng, total, n = random.Random(0), 0.0, 20000
    for _ in range(n):
        order = sorted(zip(s, c, [rng.random() for _ in s]), key=lambda t: (-t[0], t[2]))
        wrong = acc = 0
        for k, (_, ok, _) in enumerate(order, 1):
            wrong += not ok
            acc += wrong / k
        total += acc / len(s)
    assert M.aurc_ties_avg(s, c) == pytest.approx(total / n, abs=0.003)
    assert M.aurc_ties_avg(s, c) < M.aurc(s, c)          # pessimistic is worse


# --- AV ----------------------------------------------------------------------------------


def row(i, x, v, y, tier="A"):
    return {"id": f"Q{i}", "tier": tier, "x": x, "v": v, "y": y}


ROWS = [row(1, 1.0, 0.9, 1), row(2, 1.0, 0.8, 1), row(3, 0.5, 0.6, 1), row(4, 1.0, 0.4, 0),
        row(5, 0.0, 0.9, 0, "D"), row(6, 0.0, 0.3, 1), row(7, 0.67, 0.5, 0), row(8, 0.33, 0.7, 1)]


def test_av_abstains_without_a_resolved_core_sub_question_whatever_v_is():
    assert av_decide(0.0, 0.99, {"v_threshold": 0.1}) == "ABSTAIN"
    assert av_decide(None, 0.99, {"v_threshold": 0.1}) == "ABSTAIN"
    assert av_decide(0.5, 0.6, {"v_threshold": 0.6}) == "ANSWER"
    assert av_decide(0.5, 0.59, {"v_threshold": 0.6}) == "ABSTAIN"


def test_the_threshold_rule_counts_only_what_av_would_answer():
    """Q5 has v = 0.9 but x = 0: the gate closes it, so it must not count
    against thresholds below 0.9 — it is never answered."""
    c = choose_av_threshold(ROWS, 0.10)
    assert c["threshold"] == 0.6 and c["achieved_risk"] == 0.0
    assert c["coverage"] == pytest.approx(4 / 8)
    # candidates are v values of x > 0 rows only: Q5's 0.9 is not among them
    assert 0.9 in [k["threshold"] for k in c["candidates"]]     # Q1's 0.9 is
    assert all(k["coverage"] <= 6 / 8 for k in c["candidates"])  # Q5, Q6 never answered


def test_the_score_is_piecewise_like_the_decision():
    av = av_policy(ROWS, 0.10, 1.0)
    p = av["policy"]
    assert p["x_zero_rate"] == pytest.approx(1 / 2)             # Q5 wrong, Q6 right
    assert av_score(0.0, 0.99, p) == pytest.approx(0.5)
    assert av_score(1.0, 0.9, p) > av_score(1.0, 0.4, p)
    assert av["decisions"]["Q5"] == "ABSTAIN" and av["decisions"]["Q1"] == "ANSWER"


def test_av_record_keeps_the_agents_hard_rules_and_records_its_inputs():
    policy = {"v_threshold": 0.6, "x_zero_rate": 0.2,
              "model": {"feature": "v", "a": 0.0, "b": 1.0}}
    refuted = rec("D1-02", "ABSTAIN", "premise_refuted", draft="", tier="D")
    out = av_record(refuted, "", policy)
    assert out["terminal_decision"] == "ABSTAIN" and out["rule"] == "premise_refuted"
    answered = dict(rec("A03", "ANSWER", "threshold"),
                    decision={"run_features": {"fraction_resolved": 1.0}},
                    critic_findings=[{"verdict": "SUPPORTED"}] * 3 + [{"verdict": "UNSUPPORTED"}])
    out = av_record(answered, "draft", policy)
    assert out["terminal_decision"] == "ANSWER" and out["rule"] == "av_threshold"
    assert out["av_inputs"] == {"fraction_resolved": 1.0, "verified_fraction": 0.75}
    assert out["derived_from"] == answered["thread_id"]


def test_derive_writes_av_only_once_a_policy_exists(tmp_path):
    d = tmp_path / "agent" / "calibration"
    d.mkdir(parents=True)
    r = dict(rec("A03", "ANSWER", "threshold"),
             decision={"run_features": {"fraction_resolved": 1.0}},
             critic_findings=[{"verdict": "SUPPORTED"}])
    (d / "A03.json").write_text(json.dumps(r))
    s = derive("calibration", tmp_path, provider=Confident(), base_config=Config({}))
    assert s["av"] == 0 and not (tmp_path / "AV").exists()
    (tmp_path / "AV").mkdir()
    (tmp_path / "AV" / "policy.json").write_text(json.dumps(
        {"v_threshold": 0.5, "x_zero_rate": 0.1, "model": {"feature": "v", "a": 0, "b": 1}}))
    s = derive("calibration", tmp_path, provider=Confident(), base_config=Config({}))
    out = json.loads((tmp_path / "AV" / "calibration" / "A03.json").read_text())
    assert s["av"] == 1 and out["terminal_decision"] == "ANSWER"
