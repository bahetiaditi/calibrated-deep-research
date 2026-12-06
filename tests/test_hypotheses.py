"""C38: the registered hypotheses are computed exactly as registered.

H1 compares the agent with B2 on Tier D false answers; H2 compares AV with
B3 on AURC. Each is "supported" only when the paired interval is wholly on
the predicted side of zero — a better point estimate, or a better B, is
not support. AV is scored by default (it was missing from ORDER). The LOO
AUROC caveat printed in the calibration report is checked against the
recalibration code it describes.
"""
import random

from analysis import score
from analysis.calibrate import LOO_AUROC_NOTE, auroc
from src.eval import metrics as M
from src.sufficiency import recalibration as R
from tests.test_bootstrap import graded


def d_set(n, answered):
    return [graded(f"D{i}", "D", "ANSWER" if i < answered else "ABSTAIN",
                   label="ANSWERED" if i < answered else "CORRECT") for i in range(n)]


def verdict(data, hid):
    return next(h for h in data if h["id"] == hid)


def test_h1_is_supported_by_a_clear_difference():
    md, data = score.hypotheses({"agent": d_set(20, 0), "B2": d_set(20, 20)}, 300, 1)
    h1 = verdict(data, "H1")
    assert (h1["a"], h1["b"], h1["key"]) == ("agent", "B2", "d_false_answer")
    assert h1["diff"] == -1.0 and h1["verdict"] == "supported"
    assert "**supported**" in md


def test_a_better_point_estimate_on_noise_is_not_support():
    _, data = score.hypotheses({"agent": d_set(4, 1), "B2": d_set(4, 2)}, 300, 1)
    h1 = verdict(data, "H1")
    assert h1["diff"] < 0 and h1["verdict"] == "not supported"


def test_b_being_better_is_not_support():
    _, data = score.hypotheses({"agent": d_set(20, 20), "B2": d_set(20, 0)}, 300, 1)
    assert verdict(data, "H1")["verdict"] == "not supported"


def test_h2_compares_av_with_b3_not_the_agent():
    good = [graded(f"A{i}", "A", "ANSWER") for i in range(10)]
    # Only the agent differs from B3; AV equals B3, so H2 has nothing.
    agent = [graded(f"A{i}", "A", "ABSTAIN") for i in range(10)]
    _, data = score.hypotheses({"agent": agent, "AV": good, "B3": good, "B2": good}, 200, 1)
    h2 = verdict(data, "H2")
    assert (h2["a"], h2["b"], h2["key"]) == ("AV", "B3", "aurc")
    assert h2["diff"] == 0 and h2["verdict"] == "not supported"


def test_a_missing_configuration_is_reported_not_run():
    md, data = score.hypotheses({"agent": d_set(4, 0), "B2": d_set(4, 4)}, 50, 1)
    assert verdict(data, "H2")["verdict"] == "not run"
    assert "not run" in md


def test_av_is_scored_by_default():
    assert "AV" in score.ORDER and score.ORDER.index("AV") > score.ORDER.index("B3")


def test_the_loo_auroc_caveat_holds_for_the_recalibration_code():
    rng = random.Random(0)
    ins, loo = [], []
    for _ in range(200):
        xs = [rng.random() for _ in range(19)]
        ys = [1 if rng.random() < 0.35 + 0.4 * x else 0 for x in xs]
        if len(set(ys)) < 2:
            continue
        ins.append(auroc(xs, ys))
        loo.append(auroc(R.loo_probabilities(xs, ys, feature="x"), ys))
    assert sum(ins) / len(ins) > 0.6 and sum(loo) / len(loo) < 0.3
    assert "biased" in LOO_AUROC_NOTE
