"""C37.5: bootstrap intervals and paired comparisons.

Properties, not numbers: every resample keeps the benchmark's tier counts;
a paired comparison of identical configurations is exactly zero in every
resample (an unpaired one would not be); direction follows the metric;
results are reproducible from the seed.
"""
from collections import Counter
from types import SimpleNamespace

from analysis.score import comparisons, table
from src.eval import bootstrap as BS
from src.eval import metrics as M


def outs(spec):
    """spec: list of (id, tier, x) → stub outcomes."""
    return [SimpleNamespace(id=i, tier=t, x=x) for i, t, x in spec]


def mean_x(sample):
    return {"m": sum(o.x for o in sample) / len(sample) if sample else None}


DESIGN = ([(f"A{i}", "A", i % 2) for i in range(6)] + [(f"B{i}", "B", 1) for i in range(6)]
          + [(f"C{i}", "C", 0) for i in range(6)] + [(f"D{i}", "D", i % 3 == 0) for i in range(6)])


def test_every_resample_keeps_the_tier_counts():
    seen = []

    def spy(sample):
        seen.append(Counter(o.tier for o in sample))
        return mean_x(sample)

    BS.intervals(outs(DESIGN), iterations=200, keys=["m"], summarise=spy)
    assert len(seen) == 201                       # the point estimate, then 200
    assert all(c == {"A": 6, "B": 6, "C": 6, "D": 6} for c in seen)


def test_the_interval_brackets_the_point_and_collapses_when_nothing_varies():
    ci = BS.intervals(outs(DESIGN), iterations=500, keys=["m"], summarise=mean_x)["m"]
    assert ci.lo <= ci.point <= ci.hi and ci.lo < ci.hi
    flat = BS.intervals(outs([(f"A{i}", "A", 1) for i in range(6)]), iterations=200,
                        keys=["m"], summarise=mean_x)["m"]
    assert flat.lo == flat.hi == flat.point == 1.0


def test_a_proportion_interval_has_the_expected_width():
    """5 of 10 Tier D items answered falsely: the 95 % interval of a
    proportion at n = 10 spans roughly 0.2 to 0.8. A much narrower interval
    would mean the resampling is not resampling."""
    d = outs([(f"D{i}", "D", 1 if i < 5 else 0) for i in range(10)])
    ci = BS.intervals(d, iterations=2000, keys=["m"], summarise=mean_x)["m"]
    assert 0.1 <= ci.lo <= 0.3 and 0.7 <= ci.hi <= 0.9


def test_undefined_resamples_are_excluded_and_counted():
    def only_if_c(sample):
        cs = [o.x for o in sample if o.tier == "C"]
        return {"m": (sum(cs) / len(cs)) if cs and any(o.id == "C0" for o in sample) else None}

    spec = [("C0", "C", 1), ("C1", "C", 0), ("C2", "C", 0), ("A0", "A", 0)]
    ci = BS.intervals(outs(spec), iterations=400, keys=["m"], summarise=only_if_c)["m"]
    assert 0.5 < ci.defined < 0.85                # P(C0 drawn in 3 tries) ≈ 0.70


def test_the_same_seed_gives_the_same_interval():
    a = BS.intervals(outs(DESIGN), iterations=300, seed=7, keys=["m"], summarise=mean_x)
    b = BS.intervals(outs(DESIGN), iterations=300, seed=7, keys=["m"], summarise=mean_x)
    assert a == b


# --- paired ----------------------------------------------------------------------


def test_identical_configurations_differ_by_exactly_zero_in_every_resample():
    """The pairing: both sides draw the same questions. Resampled
    independently, two copies of the same data would differ by chance."""
    a = outs(DESIGN)
    (d,) = BS.paired(a, outs(DESIGN), iterations=300, keys=["m"], summarise=mean_x)
    assert d.diff.point == d.diff.lo == d.diff.hi == 0.0
    assert d.better() == "neither" and d.p_not_better == 1.0


def test_direction_follows_the_metric():
    a = outs([(f"D{i}", "D", 0) for i in range(6)])
    b = outs([(f"D{i}", "D", 1) for i in range(6)])

    def as_(key):
        return lambda s: {key: mean_x(s)["m"]}

    (lower,) = BS.paired(a, b, iterations=200, keys=["d_false_answer"],
                         summarise=as_("d_false_answer"))
    (higher,) = BS.paired(a, b, iterations=200, keys=["d_correct"], summarise=as_("d_correct"))
    assert lower.better() == "A" and lower.p_not_better == 0.0    # fewer false answers
    assert higher.better() == "B" and higher.p_not_better == 1.0  # fewer correct


def test_only_shared_questions_are_compared():
    a = outs([("A0", "A", 1), ("A1", "A", 1), ("A2", "A", 0)])
    b = outs([("A1", "A", 1), ("A2", "A", 1), ("A3", "A", 0)])
    (d,) = BS.paired(a, b, iterations=100, keys=["m"], summarise=mean_x)
    assert d.n_paired == 2 and d.a == 0.5 and d.b == 1.0


# --- score.py ----------------------------------------------------------------------


def graded(qid, tier, decision, *, label=None, cov="PRESENT"):
    record = {"id": qid, "tier": tier, "terminal_decision": decision, "rule": "threshold",
              "score": 0.9 if decision == "ANSWER" else 0.1, "budget": {}}
    judged = ({"tier_d": {"label": label}} if tier == "D"
              else {"coverage_delivered": [cov], "coverage_answer": [cov]})
    return M.grade(record, judged)


def test_the_table_prints_intervals_and_the_comparison_names_no_winner_on_noise():
    agent = [graded(f"D{i}", "D", "ABSTAIN", label="CORRECT") for i in range(3)] + \
            [graded("D3", "D", "ANSWER", label="ANSWERED")]
    b0 = [graded(f"D{i}", "D", "ANSWER", label="ANSWERED") for i in range(2)] + \
         [graded(f"D{i}", "D", "ABSTAIN", label="CORRECT") for i in (2, 3)]
    ci = {"agent": BS.intervals(agent, iterations=300)}
    row = table({"agent": M.summarise(agent)}, {}, ci)
    assert "0.250 [" in row                                     # d_false_answer 1/4
    md, data = comparisons({"agent": agent, "B0": b0}, {}, 300, 1)
    fa = next(d for d in data["B0"] if d["key"] == "d_false_answer")
    assert fa["diff"] == -0.25 and fa["n_paired"] == 4
    assert fa["better"] == "neither"            # 1 vs 2 of 4 is not evidence
    assert "agent (A) vs B0 (B) — 4 paired questions" in md


def test_an_undecided_configuration_is_compared_on_scores_only():
    agent = [graded("A0", "A", "ANSWER"), graded("A1", "A", "ABSTAIN")]
    _, data = comparisons({"agent": agent, "B3": agent}, {"B3": False}, 50, 1)
    assert {d["key"] for d in data["B3"]}.isdisjoint(
        {"d_false_answer", "d_correct", "ac_accuracy_answered", "ac_false_abstention"})
