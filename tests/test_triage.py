import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from abstain_triage.conformal import ConformalClassifier, conformal_quantile  # noqa: E402
from abstain_triage.data import make_tickets  # noqa: E402
from abstain_triage.evaluate import run_demo  # noqa: E402
from abstain_triage.model import NaiveBayes  # noqa: E402


class QuantileTests(unittest.TestCase):
    def test_quantile_value(self):
        # n=9, alpha=0.2 -> k = ceil(10 * 0.8) = 8 -> 8th smallest
        self.assertEqual(conformal_quantile([i / 10 for i in range(1, 10)], 0.2), 0.8)

    def test_too_little_data_keeps_everything(self):
        self.assertEqual(conformal_quantile([0.1, 0.2], 0.01), float("inf"))

    def test_bad_alpha(self):
        with self.assertRaises(ValueError):
            conformal_quantile([0.1], 1.5)


class ModelTests(unittest.TestCase):
    def test_probabilities_sum_to_one(self):
        model = NaiveBayes().fit(make_tickets(500, seed=1))
        p = model.predict_proba("refund my card payment")
        self.assertAlmostEqual(sum(p.values()), 1.0)
        self.assertEqual(max(p, key=p.get), "billing")

    def test_data_is_deterministic(self):
        self.assertEqual(make_tickets(20, seed=3), make_tickets(20, seed=3))


class GuaranteeTests(unittest.TestCase):
    def test_coverage_meets_promise_across_seeds(self):
        for seed in range(5):
            rep = run_demo(alpha=0.1, seed=seed, n=4000)
            # finite-sample slack of 3 points on ~1000 test tickets
            self.assertGreaterEqual(rep.coverage, 0.90 - 0.03, f"seed {seed}")

    def test_abstaining_beats_plain_accuracy(self):
        rep = run_demo(alpha=0.1, seed=0, n=4000)
        self.assertGreater(rep.auto_accuracy, rep.baseline_accuracy)
        self.assertLess(rep.auto_rate, 1.0)

    def test_smaller_alpha_means_bigger_sets(self):
        loose = run_demo(alpha=0.3, seed=2, n=4000).avg_set_size
        strict = run_demo(alpha=0.02, seed=2, n=4000).avg_set_size
        self.assertGreater(strict, loose)

    def test_never_returns_empty_set(self):
        model = NaiveBayes().fit(make_tickets(300, seed=0))
        clf = ConformalClassifier(model.predict_proba, 0.5)
        clf.qhat = -1.0  # force the fallback path
        self.assertEqual(len(clf.predict_set("anything")), 1)


if __name__ == "__main__":
    unittest.main()
