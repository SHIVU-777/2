"""Split conformal prediction on top of any model that returns class probabilities."""

from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

ProbFn = Callable[[str], Dict[str, float]]


def conformal_quantile(scores: Sequence[float], alpha: float) -> float:
    """The ceil((n+1)(1-alpha))/n empirical quantile of the calibration scores."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    n = len(scores)
    if n == 0:
        raise ValueError("need calibration data")
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return float("inf")  # too little data to promise this coverage: keep every label
    return sorted(scores)[k - 1]


class ConformalClassifier:
    """Returns a *set* of labels that contains the truth with probability >= 1 - alpha.

    Guarantee (marginal, assuming calibration and new data are exchangeable):
    P(true label in set) >= 1 - alpha. Nothing is promised about any single ticket.
    """

    def __init__(self, prob_fn: ProbFn, alpha: float = 0.1):
        self.prob_fn = prob_fn
        self.alpha = alpha
        self.qhat = float("inf")

    def calibrate(self, rows: Iterable[Tuple[str, str]]) -> "ConformalClassifier":
        scores = [1.0 - self.prob_fn(text).get(label, 0.0) for text, label in rows]
        self.qhat = conformal_quantile(scores, self.alpha)
        return self

    def predict_set(self, text: str) -> List[str]:
        probs = self.prob_fn(text)
        chosen = [c for c, p in probs.items() if 1.0 - p <= self.qhat]
        if not chosen:  # never return an empty set: fall back to the single best label
            chosen = [max(probs, key=probs.get)]
        return sorted(chosen, key=lambda c: -probs[c])

    def decide(self, text: str) -> Tuple[str, List[str]]:
        """('auto', [label]) when exactly one label survives, else ('human', candidates)."""
        labels = self.predict_set(text)
        return ("auto", labels) if len(labels) == 1 else ("human", labels)
