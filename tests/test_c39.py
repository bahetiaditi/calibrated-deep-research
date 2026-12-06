"""C39: three corrections found in review.

1. An always-answer record contributes no score to the selective metrics,
   so B2 no longer gets an AURC/ECE computed on its few live records.
2. A manifest written before a re-freeze that left the split untouched is
   accepted; any other difference still refuses.
3. The exact sign test counts discordant Tier D pairs and gives the
   one-sided binomial tail (agent vs B0 on the test split: 1 vs 8, p 0.0195).
"""
import json

import pytest

from src.eval import bootstrap as BS
from src.eval import metrics as M
from src.eval.runner import EvalRefused
from tests.test_eval_runner import FakeRun, runner


# --- 1. scores of always-answer records ----------------------------------------------


def rec(qid, rule, score, decision="ANSWER"):
    return {"id": qid, "tier": "A", "terminal_decision": decision, "rule": rule,
            "score": score, "budget": {}}


JUDGED = {"coverage_delivered": ["PRESENT"], "coverage_answer": ["PRESENT"]}


def test_an_always_answer_record_has_no_selective_score():
    o = M.grade(rec("A1", "static_always_answer", 1.0), JUDGED)
    assert o.score is None
    assert M.grade(rec("A1", "threshold", 0.7), JUDGED).score == 0.7


def test_b2s_live_scores_no_longer_make_an_aurc():
    live = [M.grade(rec(f"A{i}", "static_always_answer", 0.5 + i / 10), JUDGED) for i in range(3)]
    derived = [M.grade(rec(f"B{i}", "static_always_answer", None), JUDGED) for i in range(3)]
    s = M.summarise(live + derived)
    assert s["aurc"] is None and s["ece"] is None
    assert s["ac_accuracy_answered"] == 1.0                     # everything else is kept


# --- 2. manifests across a re-freeze ---------------------------------------------------


def write_questions(tmp_path, history_hash, batch_in_split=False):
    src = json.loads(open("benchmark/questions.json").read())
    frozen = dict(src["split_frozen"])
    frozen["history"] = [{"hash": history_hash}]
    if not batch_in_split:
        src["questions"] = [q for q in src["questions"] if not q.get("batch")]
    else:
        for q in src["questions"]:
            if q.get("batch"):
                q["split"] = "calibration"
    src["split_frozen"] = frozen
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(src))
    return path


def manifest_with(r, **change):
    r.dir.mkdir(parents=True, exist_ok=True)
    r._check_manifest()
    path = r.dir / "manifest.json"
    m = json.loads(path.read_text())
    m.update(change)
    path.write_text(json.dumps(m))


def test_a_manifest_from_an_earlier_freeze_of_an_untouched_split_resumes(tmp_path):
    qpath = write_questions(tmp_path, "OLD")
    manifest_with(runner(tmp_path, FakeRun(), questions_path=qpath), split_hash="OLD")
    runner(tmp_path, FakeRun(), questions_path=qpath)._check_manifest()   # no refusal


@pytest.mark.parametrize("change", [{"split_hash": "UNKNOWN"},
                                    {"split_hash": "OLD", "scorer": "calibrated"}])
def test_any_other_difference_still_refuses(tmp_path, change):
    qpath = write_questions(tmp_path, "OLD")
    manifest_with(runner(tmp_path, FakeRun(), questions_path=qpath), **change)
    with pytest.raises(EvalRefused, match="different settings"):
        runner(tmp_path, FakeRun(), questions_path=qpath)._check_manifest()


def test_a_split_that_received_added_questions_refuses(tmp_path):
    qpath = write_questions(tmp_path, "OLD", batch_in_split=True)
    manifest_with(runner(tmp_path, FakeRun(), questions_path=qpath), split_hash="OLD")
    with pytest.raises(EvalRefused, match="different settings"):
        runner(tmp_path, FakeRun(), questions_path=qpath)._check_manifest()


# --- 3. exact sign test ----------------------------------------------------------------


def d(qid, answered):
    return M.grade({"id": qid, "tier": "D", "terminal_decision": "ANSWER" if answered else "ABSTAIN",
                    "rule": "threshold", "score": 0.5, "budget": {}},
                   {"tier_d": {"label": "ANSWERED" if answered else "CORRECT"}})


def test_the_sign_test_counts_discordant_pairs_only():
    agent = [d("q1", True)] + [d(f"q{i}", False) for i in range(2, 10)] + [d("q10", True)]
    b0 = [d("q1", False)] + [d(f"q{i}", True) for i in range(2, 10)] + [d("q10", True)]
    t = BS.sign_test(agent, b0)
    assert (t.n_paired, t.a_only, t.b_only) == (10, 1, 8)
    assert t.p_one_sided == pytest.approx(10 / 512)             # P(X <= 1), n = 9


def test_no_discordant_pairs_gives_no_p():
    same = [d("q1", True), d("q2", False)]
    assert BS.sign_test(same, same).p_one_sided is None


def test_non_d_and_unjudged_questions_are_left_out():
    a = [d("q1", True), M.grade(rec("A1", "threshold", 0.5), JUDGED)]
    assert BS.sign_test(a, a).n_paired == 1
