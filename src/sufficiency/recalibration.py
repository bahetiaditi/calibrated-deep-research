"""One-predictor logistic recalibration (C33).

Turns a score into a probability: p = σ(a + b·x). Fitted at C33 on the
calibration split for two scores, the same way:

  agent   x = fraction of core sub-questions resolved (the heuristic's score)
  B3      x = the model's stated confidence

Why one predictor and not the C25 two-stage model: REFERENCE, "C33
pre-registration". In short, 21 threshold-decided calibration questions
with at most 14 positives support about one predictor, and stage 1's
critic-derived labels exist for 25 of 79 sub-questions.

The map is monotone increasing when b > 0, so it changes no ranking: AURC is
the score's own. What it adds is a probability scale on which τ means a
risk, and on which ECE means something.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

# L2 strength, fixed rather than tuned: there is no data to tune it on.
DEFAULT_C = 1.0


class RecalibrationError(ValueError):
    """The data cannot support a fit (one class only, too few points)."""


@dataclass(frozen=True)
class Recalibration:
    feature: str
    a: float                 # intercept
    b: float                 # slope
    c: float = DEFAULT_C
    n: int = 0
    positives: int = 0

    def predict(self, x: float | None) -> float | None:
        if x is None:
            return None
        z = self.a + self.b * float(x)
        # Numerically safe sigmoid.
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        e = math.exp(z)
        return e / (1.0 + e)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Recalibration":
        return cls(**{k: data[k] for k in ("feature", "a", "b", "c", "n", "positives") if k in data})


def fit(xs: Sequence[float], ys: Sequence[int], *, feature: str,
        c: float = DEFAULT_C) -> Recalibration:
    """Logistic regression of y on one feature, L2 with fixed C."""
    from sklearn.linear_model import LogisticRegression

    if len(xs) != len(ys):
        raise RecalibrationError("xs and ys differ in length")
    ys = [int(bool(y)) for y in ys]
    if len(set(ys)) < 2:
        raise RecalibrationError(
            f"cannot recalibrate {feature}: all {len(ys)} labels are {ys[0] if ys else '—'}")
    model = LogisticRegression(C=c, solver="lbfgs")
    model.fit([[float(x)] for x in xs], ys)
    return Recalibration(feature=feature, a=float(model.intercept_[0]),
                         b=float(model.coef_[0][0]), c=c, n=len(ys), positives=sum(ys))


def loo_probabilities(xs: Sequence, ys: Sequence[int], *, feature: str = "x",
                      c: float = DEFAULT_C, predict=None) -> list[float | None]:
    """Leave-one-out probabilities: each point predicted by a model fitted
    without it. A fold whose training labels are all one class predicts
    that class's base rate (no fit is possible); it is still a held-out
    prediction. `predict` lets a multi-feature caller supply its own fit."""
    out: list[float | None] = []
    for i in range(len(xs)):
        train_x = [x for j, x in enumerate(xs) if j != i]
        train_y = [y for j, y in enumerate(ys) if j != i]
        if predict is not None:
            out.append(predict(train_x, train_y, xs[i]))
            continue
        try:
            out.append(fit(train_x, train_y, feature=feature, c=c).predict(xs[i]))
        except RecalibrationError:
            out.append(sum(train_y) / len(train_y) if train_y else None)
    return out


def log_loss(probs: Sequence[float], ys: Sequence[int], eps: float = 1e-6) -> float:
    total = 0.0
    for p, y in zip(probs, ys):
        p = min(1 - eps, max(eps, float(p)))
        total -= math.log(p) if y else math.log(1 - p)
    return total / len(ys)


def brier(probs: Sequence[float], ys: Sequence[int]) -> float:
    return sum((float(p) - int(y)) ** 2 for p, y in zip(probs, ys)) / len(ys)


def save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text())
