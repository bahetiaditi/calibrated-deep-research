"""C40: the agency test (H3, agent vs B1) and the ablation table, registered before any run."""
import pytest

from analysis import score as S
from src.config import get_config
from src.eval import bootstrap as BS
from src.eval import metrics as M
from src.eval.configs import CONFIGS
from src.eval.runner import eval_config
from src.nodes.retriever import StaticRetriever


def o(qid, tier="A", kind="answered", correct=True, unjudged=False, calls=10):
    return M.Outcome(id=qid, tier=tier, kind=kind, correct=correct,
                     correct_if_answered=correct, score=None, unjudged=unjudged,
                     coverage=(1.0 if correct else 0.25) if kind == "answered" else None,
                     tier_d_label=None, llm_calls=calls)


# --- the metric ---------------------------------------------------------------------


def test_delivered_correct_counts_abstentions_as_not_delivered():
    outs = [o("a1"), o("a2", correct=False), o("a3", kind="abstained", correct=False),
            o("a4")]
    assert M.summarise(outs)["ac_correct_delivered"] == pytest.approx(0.5)
    # accuracy-when-answered ignores the abstention, and so reads higher
    assert M.summarise(outs)["ac_accuracy_answered"] == pytest.approx(2 / 3)


def test_tier_d_unjudged_and_failed_questions_are_left_out():
    outs = [o("a1"), o("a2", correct=False, unjudged=True), o("a3", kind="failure", correct=False),
            o("d1", tier="D", correct=True)]
    assert M.summarise(outs)["ac_correct_delivered"] == 1.0


# --- H3 -----------------------------------------------------------------------------


def configs(agent_correct, b1_correct, n=40):
    agent = [o(f"q{i}", tier="ABC"[i % 3], correct=i < agent_correct) for i in range(n)]
    b1 = [o(f"q{i}", tier="ABC"[i % 3], correct=i < b1_correct) for i in range(n)]
    return {"agent": agent, "B1": b1}


def test_h3_is_supported_by_a_clear_gain():
    _, data = S.agency(configs(30, 10), iterations=300, seed=1)
    assert data["H3"]["verdict"] == "supported"
    assert data["H3"]["lo"] > 0


def test_a_tie_is_not_support():
    _, data = S.agency(configs(20, 20), iterations=300, seed=1)
    assert data["H3"]["verdict"] == "not supported"


def test_b1_being_better_is_not_support():
    _, data = S.agency(configs(10, 30), iterations=300, seed=1)
    assert data["H3"]["verdict"] == "not supported"
    assert data["H3"]["hi"] < 0


def test_the_sign_test_counts_who_alone_delivered():
    outs = configs(30, 10)
    t = BS.sign_test(outs["agent"], outs["B1"], outcome=BS.AC_NOT_DELIVERED)
    assert (t.a_only, t.b_only) == (0, 20)        # agent never alone in failing
    assert t.p_one_sided == pytest.approx(0.5 ** 20)
    _, data = S.agency(outs, iterations=100, seed=1)
    assert data["exact"]["agent_only"] == 20 and data["exact"]["b1_only"] == 0


def test_missing_configurations_say_not_run():
    md, data = S.agency({"agent": configs(5, 5)["agent"]}, iterations=50, seed=1)
    assert data["H3"]["verdict"] == "not run"
    assert md.count("not run") >= 6 * len(S.AGENCY_KEYS)


def test_an_ablation_row_is_its_difference_from_the_agent():
    outs = configs(30, 10)
    outs["A3"] = outs.pop("B1")
    md, data = S.agency(outs, iterations=200, seed=1)
    a3 = data["ablations"]["A3"]["ac_correct_delivered"]
    assert a3["minus_agent"] == pytest.approx(10 / 40 - 30 / 40)
    assert "| A3 | D3 one round, fixed k |" in md
    assert data["H3"]["verdict"] == "not run"


def test_more_llm_calls_is_worse():
    assert "mean_llm_calls" in BS.LOWER_IS_BETTER


# --- what B1 and the ablations run ----------------------------------------------------


def test_b1_freezes_d1_to_d4_and_routing_and_keeps_d5():
    cfg = eval_config(get_config(), "B1", "test", __import__("pathlib").Path("/tmp/x"))
    for flag in ("d1_plan_revision", "d2_adaptive_route_and_query",
                 "d3_adaptive_depth_and_stopping", "d4_budget_allocation",
                 "critic_five_way_routing"):
        assert cfg.get(f"agency.{flag}") is False
    assert cfg.get("agency.d5_terminal_decision") is True
    assert cfg.get("sufficiency.scorer") == "calibrated"


@pytest.mark.parametrize("name", ["B1", "A1", "A2", "A3", "A4", "A5"])
def test_every_agency_configuration_is_runnable_on_the_test_split(name):
    assert CONFIGS[name].available and CONFIGS[name].pipeline == "graph"
    cfg = eval_config(get_config(), name, "test", __import__("pathlib").Path("/tmp/x"))
    assert cfg.get("llm.pin.judgment") == "deepinfra:openai/gpt-oss-120b"


def test_the_static_route_searches_the_whole_corpus():
    """Abstracts only (the pre-C40 default) reached 20 of 216 test gold claims."""
    r = StaticRetriever(get_config(), retriever=object(), reranker=object())
    assert r.static_route == "evidence_store"
    assert r.route_filters(r.choose_route({"text": "q"})) == {}
