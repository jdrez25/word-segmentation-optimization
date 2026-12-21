"""Count minimum-cost spaced segmentations, including ties, on exact integer scores."""

import argparse


def _prefixes(costs, k):
    """table[i][j] = (minimum cost, number attaining it) on the first i gaps."""
    impossible = (sum(costs) + 1, 0)
    table = [[(0, 1)] + [impossible] * k]
    for i, cost in enumerate(costs, 1):
        row = [(0, 1)] + [impossible] * k
        for j in range(1, min(k, (i + 1) // 2) + 1):
            skip, n_skip = table[i - 1][j]
            take, n_take = table[max(0, i - 2)][j - 1]
            take += cost
            best = min(skip, take)
            row[j] = best, (n_take if take == best else 0) + (n_skip if skip == best else 0)
        table.append(row)
    return table


class OptimalCuts:
    """Eligible costs start at gap 2. All positions below refer to actual gaps."""

    def __init__(self, costs, k):
        self.costs = tuple(costs)
        m = len(self.costs)
        if type(k) is not int or not 0 <= k <= (m + 1) // 2:
            raise ValueError("infeasible spaced cut budget")
        if any(type(c) is not int or c < 0 for c in self.costs):
            raise ValueError("use nonnegative integer costs on one common scale")
        self.k = k
        self._left = _prefixes(self.costs, k)
        self._right = _prefixes(self.costs[::-1], k)[::-1]
        self.minimum, self.count = self._left[m][k]

    def cuts_at(self, rank):
        """Return a zero-based lexicographic optimum, skipping whole subtrees."""
        if type(rank) is not int or not 0 <= rank < self.count:
            raise IndexError("rank outside the optimal set")
        m = len(self.costs)
        i, j = 0, self.k
        cuts = []
        while j:
            after = min(i + 2, m)
            cost, ways = self._right[after][j - 1]
            if self.costs[i] + cost == self._right[i][j][0]:
                if rank < ways:
                    cuts.append(i + 2)
                    i, j = after, j - 1
                    continue
                rank -= ways
            i += 1
        return tuple(cuts)

    def _join(self, start, end, forced):
        # Gap g has index g-2. Taking it excludes the neighbors at g-3 and g-1.
        left = self._left[max(0, start - 3)]
        right = self._right[min(len(self.costs), end)]
        budget = self.k - len(forced)
        target = self.minimum - sum(self.costs[g - 2] for g in forced)
        total = 0
        for j in range(budget + 1):
            a, na = left[j]
            b, nb = right[budget - j]
            if a + b == target:
                total += na * nb
        return total

    def boundary_counts(self):
        """Number of optima using each eligible gap, in input order."""
        return tuple(self._join(g, g, (g,)) for g in range(2, len(self.costs) + 2))

    def word_count(self, start, end, n):
        """Count solutions recovering the exact span [start, end) in n syllables."""
        if any(type(v) is not int for v in (start, end, n)):
            raise ValueError("span coordinates must be integers")
        if not 0 <= start < end <= n or len(self.costs) != max(0, n - 3):
            raise ValueError("span or utterance length inconsistent with the scores")
        forced = tuple(g for g in (start, end) if g not in (0, n))
        if any(g == 1 or g == n - 1 for g in forced):
            return 0
        if len(forced) == 2 and end == start + 1:
            return 0
        return self._join(start, end, forced)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("k", type=int, help="number of nonadjacent cuts")
    parser.add_argument("costs", nargs="*", type=int, help="integer costs, beginning at gap 2")
    parser.add_argument("--rank", type=int, default=0, help="zero-based index, earliest first")
    args = parser.parse_args()
    try:
        solutions = OptimalCuts(args.costs, args.k)
        cuts = solutions.cuts_at(args.rank)
    except (ValueError, IndexError) as exc:
        parser.error(str(exc))
    print(f"Minimum cost: {solutions.minimum}   Optimal sets: {solutions.count}")
    print(f"Rank {args.rank}: {cuts}")
    for gap, count in enumerate(solutions.boundary_counts(), 2):
        print(f"Gap {gap}: {count} of {solutions.count}")


if __name__ == "__main__":
    main()
