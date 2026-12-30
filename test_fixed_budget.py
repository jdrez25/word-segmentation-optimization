"""Regression cases for cut selection and exact tie-breaking."""

import json
import unittest
from itertools import pairwise
from pathlib import Path

from fixed_budget import constrained, fit, strict, unrestricted


class TestCuts(unittest.TestCase):
    def test_worked_examples(self):
        fixture = Path(__file__).with_name("examples") / "cuts.json"
        for case in json.loads(fixture.read_text(encoding="utf-8")):
            with self.subTest(case=case["name"]):
                costs, k = case["costs"], case["k"]
                self.assertEqual(constrained(costs, k), tuple(case["spaced"]))
                self.assertEqual(unrestricted(costs, k), tuple(case["free"]))

    def test_rounding_changes_the_winning_pair(self):
        # The two cheapest pairs among gaps 2 through 5 both cost 3/10.
        costs = [4, 3, 2, 3]
        self.assertEqual(constrained(costs, 2), (2, 4))
        self.assertGreater(0.20 + 0.10, 0.15 + 0.15)
        self.assertEqual(constrained([c / 20 for c in costs], 2), (3, 5))

    def test_tie_survives_fitting(self):
        # A second dip at gap 7 makes the budget two in the full scoring rule.
        stream = tuple("abcdefghi")
        turns = [stream] + [("b",)] * 4 + [("g",)] * 3
        turns += [("c", "d")] * 2 + [("c",)] * 17 + [("d",)] * 7
        turns += [("e", "f")] * 2 + [("e",)] * 17
        scores, scale = fit(turns)
        costs = [scores[pair] for pair in pairwise(stream)]
        self.assertEqual(strict(costs), (4, 7))
        self.assertEqual([c * 20 for c in costs[1:5]], [scale * x for x in [4, 3, 2, 3]])
        self.assertEqual(constrained(costs[1:-1], 2), (2, 4))

    def test_invalid_cut_problem(self):
        for costs, k in [([1, -5, 1], 2), ([1, 2], 2), ([2, 3], -1)]:
            with self.subTest(costs=costs, k=k), self.assertRaises(ValueError):
                constrained(costs, k)
        self.assertEqual(unrestricted([2, 1], 2), (2, 3))
        for k in (-1, 3, True, 1.5):
            with self.subTest(k=k), self.assertRaises(ValueError):
                unrestricted([2, 1], k)

    def test_scaling_preserves_exact_ties(self):
        for solver in (constrained, unrestricted):
            with self.subTest(solver=solver.__name__):
                original = [3, 1, 1, 2, 2, 3]
                scaled = [score * 10**30 for score in original]
                self.assertEqual(solver(original, 2), solver(scaled, 2))


if __name__ == "__main__":
    unittest.main()
