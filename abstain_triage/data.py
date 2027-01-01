"""Synthetic support tickets. Fully deterministic for a given seed.

Each ticket mixes words from its own category, words from the general pool, and
with some probability words from a second category, so the classes overlap the
way real tickets do (a login problem that mentions billing, and so on).
"""

from __future__ import annotations

import random
from typing import List, Tuple

CATEGORIES = {
    "billing": "invoice refund charge charged payment card receipt subscription price overcharged billing".split(),
    "login": "password login locked reset account signin access username verification code otp".split(),
    "bug": "crash error bug broken freezes exception slow loading blank screen fails".split(),
    "shipping": "delivery package courier tracking shipped delayed address parcel arrived missing".split(),
    "feature": "request wish feature add support integrate dark mode export option suggestion".split(),
}
GENERAL = "hello please help my the is not can you i have with for this again since today after when why".split()


def make_tickets(n: int, seed: int = 0, overlap: float = 0.3) -> List[Tuple[str, str]]:
    rng = random.Random(seed)
    labels = list(CATEGORIES)
    rows = []
    for _ in range(n):
        label = rng.choice(labels)
        other = rng.choice([c for c in labels if c != label])
        words = [rng.choice(CATEGORIES[label]) for _ in range(rng.randint(2, 4))]
        words += [rng.choice(GENERAL) for _ in range(rng.randint(3, 6))]
        if rng.random() < overlap:
            words += [rng.choice(CATEGORIES[other]) for _ in range(rng.randint(2, 4))]
        rng.shuffle(words)
        rows.append((" ".join(words), label))
    return rows
