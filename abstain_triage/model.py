"""A small multinomial Naive Bayes text classifier with no dependencies."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Tuple

_TOKEN = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> List[str]:
    return _TOKEN.findall(text.lower())


class NaiveBayes:
    def __init__(self, smoothing: float = 1.0):
        self.smoothing = smoothing
        self.labels: List[str] = []
        self.log_prior: Dict[str, float] = {}
        self.word_counts: Dict[str, Counter] = defaultdict(Counter)
        self.totals: Dict[str, int] = {}
        self.vocab: set = set()

    def fit(self, rows: Iterable[Tuple[str, str]]) -> "NaiveBayes":
        class_docs: Counter = Counter()
        for text, label in rows:
            class_docs[label] += 1
            for tok in tokenize(text):
                self.word_counts[label][tok] += 1
                self.vocab.add(tok)
        n = sum(class_docs.values())
        self.labels = sorted(class_docs)
        self.log_prior = {c: math.log(class_docs[c] / n) for c in self.labels}
        self.totals = {c: sum(self.word_counts[c].values()) for c in self.labels}
        return self

    def predict_proba(self, text: str) -> Dict[str, float]:
        v = len(self.vocab)
        toks = [t for t in tokenize(text) if t in self.vocab]
        scores = {}
        for c in self.labels:
            denom = self.totals[c] + self.smoothing * v
            s = self.log_prior[c]
            for t in toks:
                s += math.log((self.word_counts[c][t] + self.smoothing) / denom)
            scores[c] = s
        m = max(scores.values())
        exp = {c: math.exp(s - m) for c, s in scores.items()}
        z = sum(exp.values())
        return {c: e / z for c, e in exp.items()}

    def predict(self, text: str) -> str:
        p = self.predict_proba(text)
        return max(p, key=p.get)
