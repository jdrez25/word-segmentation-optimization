"""Compare four segmentation rules with a fixed prediction budget per utterance.

Python 3.10+ standard library. Pass the directory containing en/ and de/.
All transition counts and decisions are exact. Metrics are rounded to floating
point only for summaries. No speech, participant or per-turn records are saved.
"""
import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from collections import Counter
from fractions import Fraction
from itertools import accumulate, combinations, pairwise, product
from pathlib import Path


def read_corpus(path):
    turns = []
    dropped = Counter()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        words = tuple(tuple(w.split("/")) for w in line.split())
        if not words:
            dropped["blank"] += 1
            continue
        if any("" in word for word in words):
            dropped["empty_syllable"] += 1
            continue
        syllables = tuple(s for w in words for s in w)
        gold = tuple(accumulate(map(len, words)))[:-1]
        spans = pairwise((0,) + gold + (len(syllables),))
        assert tuple(syllables[a:b] for a, b in spans) == words
        turns.append((syllables, gold))
    return turns, dropped


def fit(streams):
    """Estimate P(b|a) = count(a,b) / count(a) in units of 1/scale."""
    unigram, bigram = Counter(), Counter()
    n = 0
    for stream in streams:
        unigram.update(stream)
        bigram.update(pairwise(stream))
        n += 1
    assert bigram.total() == unigram.total() - n
    # One exact integer scale lets us compare costs without rounded probabilities.
    scale = math.lcm(*set(unigram.values()))
    scores = {(a, b): count * (scale // unigram[a]) for (a, b), count in bigram.items()}
    return scores, scale


def strict(scores):
    """Return actual gap positions. The first score is gap 1."""
    return tuple(i + 1 for i in range(1, len(scores) - 1)
                 if scores[i - 1] > scores[i] < scores[i + 1])


def spaced(cuts):
    return all(y - x >= 2 for x, y in pairwise(cuts))


def constrained(costs, k):
    """Minimum cost of k spaced cuts. States use suffixes for earliest tie-breaks.

    F(i,j) = min(F(i+1,j), costs[i]+F(i+2,j-1)). Prefer inclusion on ties.
    O((m+1)(k+1)) cells and integer operations, plus linear reconstruction.
    """
    m = len(costs)
    if type(k) is not int or not 0 <= k <= (m + 1) // 2:
        raise ValueError("infeasible spaced cut budget")
    if any(c < 0 for c in costs):
        raise ValueError("cut costs must be nonnegative")
    if not k:
        return ()
    inf = sum(costs) + 1
    value = [[0] + [inf] * k for _ in range(m + 2)]
    for i in reversed(range(m)):
        for j in range(1, min(k, (m - i + 1) // 2) + 1):
            value[i][j] = min(value[i + 1][j], costs[i] + value[i + 2][j - 1])
    i, j = 0, k
    cuts = []
    while j:
        if value[i][j] == costs[i] + value[i + 2][j - 1]:
            cuts.append(i + 2)
            i, j = i + 2, j - 1
        else:
            i += 1
    assert sum(costs[p - 2] for p in cuts) == value[0][k]
    return tuple(cuts)


def unrestricted(costs, k):
    if type(k) is not int or not 0 <= k <= len(costs):
        raise ValueError("infeasible cut budget")
    # Stable sorting retains the earliest position among equal scores.
    cheapest = sorted(range(len(costs)), key=costs.__getitem__)[:k]
    return tuple(i + 2 for i in sorted(cheapest))


def expand(subset):
    """Map a sorted subset of 0..m-k to spaced eligible gaps 2..m+1."""
    return tuple(x + 2 + j for j, x in enumerate(subset))


def uniform_spaced(m, k, rng):
    if k == 0:
        return ()
    return expand(sorted(rng.sample(range(m - k + 1), k)))


def spans(n, cuts):
    return set(pairwise((0,) + cuts + (n,)))


def measure(cuts, scores, gold_set, gold_spans):
    hit = len(gold_set.intersection(cuts))
    words = len(gold_spans.intersection(spans(len(scores) + 1, cuts)))
    cost = sum(scores[p - 1] for p in cuts)
    return hit, words, cost


class Totals:
    """Pool boundaries and average exact-word precision and recall over turns."""
    def __init__(self):
        self.hits = self.exact = self.cost = self.pred = self.gold = self.n = 0
        self.exact_by_pred, self.exact_by_gold, self.hits_by_gold = Counter(), Counter(), Counter()

    def add(self, row, k, g):
        hit, exact, cost = row
        self.n += 1
        self.pred += k
        self.gold += g
        self.hits += hit
        self.exact += exact
        self.cost += cost
        self.exact_by_pred[k + 1] += exact
        self.exact_by_gold[g + 1] += exact
        if g:
            self.hits_by_gold[g] += hit

    def report(self, scale, multi):
        def ratio(a, b):
            return a / b if b else None

        def macro(counter, count):
            return float(sum(Fraction(v, k) for k, v in counter.items()) / count) if count else None

        return dict(turns=self.n, true_boundaries=self.gold, predictions=self.pred,
                    hits=self.hits, false_cuts=self.pred - self.hits, missed=self.gold - self.hits,
                    precision=ratio(self.hits, self.pred), recall=ratio(self.hits, self.gold),
                    boundary_f1=ratio(2 * self.hits, self.gold + self.pred),
                    macro_boundary_recall=macro(self.hits_by_gold, multi),
                    exact_words=self.exact, macro_word_precision=macro(self.exact_by_pred, self.n),
                    macro_word_recall=macro(self.exact_by_gold, self.n),
                    selected_probability_sum=self.cost / scale)


def self_test():
    # Enumerate every ternary score vector and feasible cut budget for m up to 7.
    checks = 0
    for m in range(8):
        for k in range((m + 1) // 2 + 1):
            options = list(combinations(range(2, m + 2), k))
            feasible = [x for x in options if spaced(x)]
            images = [expand(x) for x in combinations(range(m - k + 1), k)]
            assert images == feasible
            for x in images:
                assert expand(tuple(p - 2 - j for j, p in enumerate(x))) == x
            for costs in product((1, 2, 3), repeat=m):
                def key(cuts):
                    return sum(costs[p - 2] for p in cuts), cuts
                c, d = constrained(costs, k), unrestricted(costs, k)
                assert key(c) == min(map(key, feasible))
                assert key(d) == min(map(key, options))
                assert key(d)[0] <= key(c)[0] and (k >= 2 or c == d)
                checks += 1
    assert strict((8, 1, 7)) == (2,)
    assert strict((8, 1, 1, 7)) == strict((8, 7)) == ()
    assert measure((2,), (8, 1, 7), set(), {(0, 4)}) == (0, 0, 1)
    assert measure((), (8, 7), {1, 2}, spans(3, (1, 2))) == (0, 0, 0)
    scores, scale = fit([("a", "b"), ("c", "a")])
    assert scores == {("a", "b"): scale // 2, ("c", "a"): scale} and scale == 2
    return checks


def run(path, seed, draws):
    turns, dropped = read_corpus(path)
    scores, scale = fit(s for s, _ in turns)
    deterministic = {name: Totals() for name in ("A", "C", "D")}
    random_totals = [Totals() for _ in range(draws)]
    generators = [random.Random(seed + d) for d in range(draws)]
    budget = Counter()
    comparisons = {"C_minus_A": Counter(), "D_minus_C": Counter()}
    for stream, gold in turns:
        probs = tuple(scores[pair] for pair in pairwise(stream))
        eligible = probs[1:-1]
        m = len(eligible)
        a = strict(probs)
        k = len(a)
        budget[k] += 1
        c, d = constrained(eligible, k), unrestricted(eligible, k)
        assert spaced(a) and spaced(c) and (k >= 2 or c == d)
        gold_set, gold_spans = set(gold), spans(len(stream), gold)
        cache = {}

        def score(cuts):
            if cuts not in cache:
                assert len(set(cuts)) == len(cuts) == k and all(2 <= p <= m + 1 for p in cuts)
                cache[cuts] = measure(cuts, probs, gold_set, gold_spans)
            return cache[cuts]

        for name, cuts in zip(("A", "C", "D"), (a, c, d)):
            deterministic[name].add(score(cuts), k, len(gold))
        for name, old, new in (("C_minus_A", a, c), ("D_minus_C", c, d)):
            oh, ow, oc = score(old)
            nh, nw, nc = score(new)
            assert nc <= oc
            summary = comparisons[name]
            summary["changed_turns"] += int(new != old)
            summary["strict_cost_reductions"] += int(nc < oc)
            summary["hit_delta"] += nh - oh
            summary["exact_word_delta"] += nw - ow
            summary["cost_delta"] += nc - oc
            summary["turns_gaining_hits"] += int(nh > oh)
            summary["turns_losing_hits"] += int(nh < oh)
            if nc < oc:
                summary["hit_delta_on_strict_cost_reductions"] += nh - oh
                summary["word_delta_on_strict_cost_reductions"] += nw - ow
            # A recovered monosyllabic token is a one-syllable span whose
            # two endpoints match the reference positions exactly.
            if old != new:
                gained = (spans(len(stream), new) - spans(len(stream), old)) & gold_spans
                lost = (spans(len(stream), old) - spans(len(stream), new)) & gold_spans
                assert len(gained) - len(lost) == nw - ow
                summary["one_syllable_word_delta"] += (
                    sum(y - x == 1 for x, y in gained) - sum(y - x == 1 for x, y in lost))
                summary["longer_word_delta"] += (
                    sum(y - x > 1 for x, y in gained) - sum(y - x > 1 for x, y in lost))
        for total, rng in zip(random_totals, generators):
            b = uniform_spaced(m, k, rng)
            assert spaced(b)
            total.add(score(b), k, len(gold))

    multi = sum(bool(g) for _, g in turns)
    results = {name: total.report(scale, multi) for name, total in deterministic.items()}
    b_rows = [item.report(scale, multi) for item in random_totals]
    for total in (*deterministic.values(), *random_totals):
        assert total.pred == deterministic["A"].pred and total.gold == deterministic["A"].gold
        assert total.n == len(turns)
    for name, counts in comparisons.items():
        assert counts["exact_word_delta"] == counts["one_syllable_word_delta"] + counts["longer_word_delta"]
        counts["cost_delta"] /= scale
        new, old = name.split("_minus_")
        denom = deterministic[old].pred + deterministic[old].gold
        delta = 2 * counts["hit_delta"] / denom if denom else None
        if denom:
            assert math.isclose(delta, results[new]["boundary_f1"] - results[old]["boundary_f1"],
                                abs_tol=1e-14)
        counts["boundary_f1_delta_pp"] = 100 * delta if denom else None
    b_summary = {}
    for key in b_rows[0]:
        values = [r[key] for r in b_rows]
        if all(x is not None for x in values):
            b_summary[key] = dict(mean=statistics.mean(values), sd=statistics.stdev(values))
    return dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                rejected=dict(dropped), turns=len(turns), turns_k_ge_2=sum(v for k, v in budget.items() if k >= 2),
                budget_histogram=dict(budget), rules=results, comparisons=comparisons,
                B_seed_first=seed, B_draws=draws, B_summary=b_summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, nargs="?", help="Directory containing en/ and de/")
    parser.add_argument("--output", type=Path, default=Path("fixed_budget.json"))
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--draws", type=int, default=99)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so assertions are enabled.")
    if args.draws < 2 or (args.raw is None and not args.test_only):
        parser.error("Specify raw input directory and at least two draws or use --test-only.")
    checks = self_test()
    print(f"Passed {checks:,} score-vector / budget checks against exhaustive enumeration.", flush=True)
    if args.test_only:
        return
    table = {"python": sys.version.split()[0], "enumeration_cases": checks,
             "rules": {"A": "Strict local minima", "B": "Uniform spaced cuts",
                       "C": "Minimum total cost with spacing", "D": "Minimum total cost without spacing"},
             "B_rng": "Python random.Random, seed B_seed_first + zero-based draw number",
             "scales": "Rates are proportions unless marked pp. Word metrics average over all turns."}
    for code, language, seed in (("en", "English", 270000), ("de", "German", 270000 + args.draws)):
        table[language] = run(args.raw / code / f"{language}-syl.txt", seed, args.draws)
        print(language, table[language]["comparisons"], flush=True)
    args.output.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
