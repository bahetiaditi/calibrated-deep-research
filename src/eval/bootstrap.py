"""Bootstrap confidence intervals for the §6 metrics (C37.5).

n = 24 per split. A point estimate at that size says little on its own: one
question moves a tier rate by 1/6. Every metric in the results table carries
a 95 % percentile interval, and every comparison between configurations is a
paired difference with its own interval.

Two choices, both recorded in REFERENCE (C37.5):

  stratified by tier   resampling is within each tier (A, B, C, D), so every
                       resample keeps the benchmark's fixed design — six of
                       each answerable tier and the Tier D items — instead of
                       a random mix that could contain no D question at all.
                       The interval is then for "this design, other questions
                       like these", which is what the benchmark claims to be.

  paired               a comparison resamples the SAME question ids for both
                       configurations. B2 and B3 are derived from the agent's
                       own runs (C34) precisely so that question difficulty
                       cancels; an unpaired bootstrap would add it back.

Metrics come from `metrics.summarise`, unchanged: the interval is around the
number the table reports, computed the same way. A resample in which a
metric is undefined (no answered A–C question, say) is left out of that
metric's interval, and the share that was defined is reported.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

from src.eval import metrics as M

# Metrics that get intervals: rates and scores. Counts (n, failures,
# unjudged) are facts about the run, not estimates.
CI_KEYS = ("ac_accuracy_answered", "ac_false_abstention", "ac_mean_coverage",
           "d_correct", "d_false_answer", "d_wrong_reason", "hallucination",
           "halluc_uncited", "miscitation", "aurc", "aurc_ties_avg", "acc_at_80_coverage", "ece")
# For a comparison, which direction is better. Absent = higher is better.
LOWER_IS_BETTER = {"ac_false_abstention", "d_false_answer", "d_wrong_reason",
                   "hallucination", "halluc_uncited", "miscitation", "aurc", "aurc_ties_avg", "ece",
                   "mean_llm_calls"}
# The comparisons each claim rests on (README §1.4). Every other present
# configuration is compared with the agent on all of these.
COMPARE_KEYS = ("d_false_answer", "d_correct", "ac_accuracy_answered", "ac_false_abstention",
                "hallucination", "aurc", "aurc_ties_avg", "ece")
DEFAULT_ITERATIONS = 1000
DEFAULT_SEED = 20261130
ALPHA = 0.05


@dataclass(frozen=True)
class Interval:
    point: float | None
    lo: float | None
    hi: float | None
    defined: float          # share of resamples where the metric was defined

    def fmt(self) -> str:
        if self.point is None:
            return "—"
        if self.lo is None:
            return M.fmt(self.point)
        return f"{M.fmt(self.point)} [{self.lo:.2f}, {self.hi:.2f}]"


@dataclass(frozen=True)
class Difference:
    key: str
    a: float | None
    b: float | None
    diff: Interval          # a − b
    n_paired: int
    # Share of resamples in which A is NOT better than B (ties count): a
    # one-sided bootstrap p-value, reported as a number, never as a verdict.
    p_not_better: float | None

    def better(self) -> str:
        """'A' / 'B' only when the whole interval is on one side of zero."""
        d = self.diff
        if d.lo is None or d.hi is None:
            return "—"
        lower = self.key in LOWER_IS_BETTER
        if d.hi < 0:
            return "A" if lower else "B"
        if d.lo > 0:
            return "B" if lower else "A"
        return "neither"


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear interpolation between order statistics (numpy's default)."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def _interval(point, values: list[float], iterations: int) -> Interval:
    defined = len(values) / iterations if iterations else 0.0
    if point is None or not values:
        return Interval(point, None, None, defined)
    values = sorted(values)
    return Interval(point, _percentile(values, ALPHA / 2),
                    _percentile(values, 1 - ALPHA / 2), defined)


def _strata(ids: Iterable[str], tier_of: Callable[[str], str]) -> list[list[str]]:
    groups: dict[str, list[str]] = {}
    for qid in ids:
        groups.setdefault(tier_of(qid), []).append(qid)
    return [sorted(v) for _, v in sorted(groups.items())]


def _resample(strata: list[list[str]], rng: random.Random) -> list[str]:
    return [rng.choice(group) for group in strata for _ in group]


def intervals(outcomes: Sequence[M.Outcome], *, iterations: int = DEFAULT_ITERATIONS,
              seed: int = DEFAULT_SEED, keys: Sequence[str] = CI_KEYS,
              summarise: Callable = M.summarise) -> dict[str, Interval]:
    """A 95 % interval for each metric, resampling questions within tiers."""
    by_id = {o.id: o for o in outcomes}
    point = summarise(list(outcomes))
    strata = _strata(by_id, lambda q: by_id[q].tier)
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(iterations):
        s = summarise([by_id[q] for q in _resample(strata, rng)])
        for k in keys:
            if s.get(k) is not None:
                samples[k].append(float(s[k]))
    return {k: _interval(point.get(k), samples[k], iterations) for k in keys}


def paired(a: Sequence[M.Outcome], b: Sequence[M.Outcome], *,
           iterations: int = DEFAULT_ITERATIONS, seed: int = DEFAULT_SEED,
           keys: Sequence[str] = COMPARE_KEYS,
           summarise: Callable = M.summarise) -> list[Difference]:
    """A − B on the questions both configurations have, resampled together.

    Only shared question ids are compared: a question one configuration
    failed on (or has not run) is not compared at all, rather than compared
    against nothing. `n_paired` says how many were.
    """
    a_by, b_by = {o.id: o for o in a}, {o.id: o for o in b}
    shared = sorted(set(a_by) & set(b_by))
    if not shared:
        return []
    pa = summarise([a_by[q] for q in shared])
    pb = summarise([b_by[q] for q in shared])
    strata = _strata(shared, lambda q: a_by[q].tier)
    rng = random.Random(seed)
    diffs: dict[str, list[float]] = {k: [] for k in keys}
    not_better: dict[str, int] = {k: 0 for k in keys}
    for _ in range(iterations):
        ids = _resample(strata, rng)
        sa = summarise([a_by[q] for q in ids])
        sb = summarise([b_by[q] for q in ids])
        for k in keys:
            if sa.get(k) is None or sb.get(k) is None:
                continue
            d = float(sa[k]) - float(sb[k])
            diffs[k].append(d)
            if (d >= 0) if k in LOWER_IS_BETTER else (d <= 0):
                not_better[k] += 1
    out = []
    for k in keys:
        point = (None if pa.get(k) is None or pb.get(k) is None
                 else float(pa[k]) - float(pb[k]))
        n_def = len(diffs[k])
        out.append(Difference(
            key=k, a=pa.get(k), b=pb.get(k),
            diff=_interval(point, diffs[k], iterations),
            n_paired=len(shared),
            p_not_better=(not_better[k] / n_def) if n_def else None))
    return out


# --- C39: exact paired test for a per-question yes/no outcome -------------------------

D_FALSE_ANSWER = lambda o: (o.tier_d_label == "ANSWERED"           # noqa: E731
                            if o.tier == "D" and o.kind in ("answered", "abstained")
                            and not o.unjudged else None)


# C40: an answerable question that did not get a correct delivered answer
# (wrong, or declined). Lower is better, so the sign test reads as for
# D_FALSE_ANSWER: A is better when a_only < b_only.
AC_NOT_DELIVERED = lambda o: (not o.correct                       # noqa: E731
                              if o.tier in ("A", "B", "C") and o.kind in ("answered", "abstained")
                              and not o.unjudged else None)


@dataclass(frozen=True)
class SignTest:
    """Discordant pairs and the exact one-sided sign test (McNemar, exact).

    `a_only`: questions where A has the outcome and B does not; `b_only` the
    reverse. For a lower-is-better outcome A is better when a_only < b_only;
    p is P(X <= a_only) for X ~ Binomial(a_only + b_only, 1/2). Concordant
    pairs carry no information about the difference and are only counted.
    """

    n_paired: int
    a_only: int
    b_only: int
    p_one_sided: float | None


def sign_test(a: Sequence[M.Outcome], b: Sequence[M.Outcome],
              outcome: Callable = D_FALSE_ANSWER) -> SignTest:
    a_by, b_by = {o.id: o for o in a}, {o.id: o for o in b}
    pairs = [(outcome(a_by[q]), outcome(b_by[q])) for q in sorted(set(a_by) & set(b_by))]
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
    a_only = sum(bool(x) and not y for x, y in pairs)
    b_only = sum(bool(y) and not x for x, y in pairs)
    n = a_only + b_only
    p = (sum(math.comb(n, k) for k in range(a_only + 1)) / 2 ** n) if n else None
    return SignTest(n_paired=len(pairs), a_only=a_only, b_only=b_only, p_one_sided=p)
