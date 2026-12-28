import unittest
from uai import fit


class CountedScore(float):
    comparisons = 0

    def __lt__(self, other):
        type(self).comparisons += 1
        return super().__lt__(other)

    def __eq__(self, other):
        type(self).comparisons += 1
        return super().__eq__(other)


class PercentileScalingTests(unittest.TestCase):
    def test_ties_missing_values_and_singletons_keep_their_ranks(self):
        self.assertEqual(fit._percentiles([10, 10, None, 30]), [0.25, 0.25, None, 1.0])
        self.assertEqual(fit._percentiles([None, 10]), [None, 1.0])
        self.assertEqual(fit._percentiles([None, None]), [None, None])
        self.assertEqual(fit._percentiles([5, 5, 5]), [0.5, 0.5, 0.5])

    def test_catalog_growth_does_not_require_pairwise_score_comparisons(self):
        size = 512
        scores = [CountedScore(i) for i in range(size)]
        CountedScore.comparisons = 0
        ranked = fit._percentiles(scores)
        self.assertEqual(ranked[0], 0.0)
        self.assertEqual(ranked[-1], 1.0)
        self.assertLess(CountedScore.comparisons, size * 40)


if __name__ == "__main__":
    unittest.main()
