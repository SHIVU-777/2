from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from .conformal import ConformalClassifier
from .data import make_tickets
from .model import NaiveBayes


@dataclass
class Report:
    alpha: float
    n_test: int
    coverage: float
    auto_rate: float
    auto_accuracy: float
    baseline_accuracy: float
    avg_set_size: float


def evaluate(clf: ConformalClassifier, model: NaiveBayes, test: List[Tuple[str, str]], alpha: float) -> Report:
    covered = auto = auto_correct = base_correct = 0
    sizes = 0
    for text, label in test:
        labels = clf.predict_set(text)
        sizes += len(labels)
        covered += label in labels
        base_correct += model.predict(text) == label
        if len(labels) == 1:
            auto += 1
            auto_correct += labels[0] == label
    n = len(test)
    return Report(
        alpha=alpha,
        n_test=n,
        coverage=covered / n,
        auto_rate=auto / n,
        auto_accuracy=(auto_correct / auto) if auto else float("nan"),
        baseline_accuracy=base_correct / n,
        avg_set_size=sizes / n,
    )


def run_demo(alpha: float = 0.1, seed: int = 0, n: int = 3000, overlap: float = 0.3) -> Report:
    data = make_tickets(n, seed, overlap)
    k = n // 2
    train, rest = data[:k], data[k:]
    cal, test = rest[: len(rest) // 2], rest[len(rest) // 2:]
    model = NaiveBayes().fit(train)
    clf = ConformalClassifier(model.predict_proba, alpha).calibrate(cal)
    return evaluate(clf, model, test, alpha)
