"""Check counts, marginals and unranking against independent enumeration."""

import unittest
from collections import Counter
from importlib.util import find_spec
from itertools import combinations, pairwise, product
from math import comb

from ties import OptimalCuts

if find_spec("fixed_budget"):
    from fixed_budget import constrained, fit, strict
else:
    constrained = None


def cases():
    for m in range(8):
        for k in range((m + 1) // 2 + 1):
            feasible = [cuts for cuts in combinations(range(2, m + 2), k)
                        if all(y - x > 1 for x, y in pairwise(cuts))]
            for costs in product((1, 2, 3), repeat=m):
                totals = {cuts: sum(costs[g - 2] for g in cuts) for cuts in feasible}
                best = min(totals.values())
                yield costs, k, best, [cuts for cuts in feasible if totals[cuts] == best]


class TestOptimalCuts(unittest.TestCase):
    def test_every_small_optimum(self):
        checked = 0
        for costs, k, best, optima in cases():
            n = len(costs) + 3
            result = OptimalCuts(costs, k)
            self.assertEqual((result.minimum, result.count), (best, len(optima)))
            self.assertEqual([result.cuts_at(i) for i in range(result.count)], optima)
            counts = Counter(g for cuts in optima for g in cuts)
            self.assertEqual(result.boundary_counts(), tuple(counts[g] for g in range(2, n - 1)))
            spans = Counter(word for cuts in optima for word in pairwise((0,) + cuts + (n,)))
            for a, b in combinations(range(n + 1), 2):
                self.assertEqual(result.word_count(a, b, n), spans[a, b], (costs, k, a, b))
            checked += 1
        self.assertEqual(checked, 15172)

    @unittest.skipIf(constrained is None, "requires fixed_budget.py from the main repository")
    def test_first_rank_matches_original(self):
        for costs, k, _, _ in cases():
            self.assertEqual(OptimalCuts(costs, k).cuts_at(0), constrained(costs, k))

    @unittest.skipIf(constrained is None, "requires fixed_budget.py from the main repository")
    def test_fitted_example(self):
        stream = tuple("abcdefghi")
        turns = [stream] + [("b",)] * 4 + [("g",)] * 3
        turns += [("c", "d")] * 2 + [("c",)] * 17 + [("d",)] * 7
        turns += [("e", "f")] * 2 + [("e",)] * 17
        scores, scale = fit(turns)
        costs = [scores[pair] for pair in pairwise(stream)]
        self.assertEqual([c * 60 for c in costs], [c * scale for c in (60, 12, 9, 6, 9, 20, 15, 60)])
        self.assertEqual(strict(costs), (4, 7))
        result = OptimalCuts(costs[1:-1], 2)
        self.assertEqual(result.count, 2)
        self.assertEqual((result.cuts_at(0), result.cuts_at(1)), ((2, 4), (3, 5)))
        self.assertEqual([result.word_count(a, b, 9) for a, b in pairwise((0, 2, 4, 9))], [1, 1, 1])

    def test_flat_scores_without_enumeration(self):
        m, k = 200, 60
        result = OptimalCuts([0] * m, k)
        self.assertEqual(result.count, comb(m - k + 1, k))
        self.assertEqual(sum(result.boundary_counts()), k * result.count)
        self.assertEqual(result.cuts_at(result.count - 1), tuple(range(m - 2 * k + 3, m + 2, 2)))

    def test_short_turns_and_invalid_inputs(self):
        for n in (1, 2, 3):
            self.assertEqual(OptimalCuts([], 0).word_count(0, n, n), 1)
        for costs, k in [([1, 2], 2), ([1], -1), ([0.1], 1), ([-1], 1), ([1], True)]:
            with self.assertRaises(ValueError):
                OptimalCuts(costs, k)
        result = OptimalCuts([2**60 + 1, 2**60], 1)
        self.assertEqual(result.cuts_at(0), (3,))
        for rank in (-1, 1, 0.5):
            with self.assertRaises(IndexError):
                result.cuts_at(rank)
        with self.assertRaises(ValueError):
            result.word_count(0, 6, 6)


if __name__ == "__main__":
    unittest.main()
