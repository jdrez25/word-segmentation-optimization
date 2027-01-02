# Which cuts survive a different tie break?

If two ways of splitting a sentence cost the same, [my optimizer](fixed_budget.py) takes the earlier cuts. Could that choice alone take me from recovering every word to missing all of them?

Consider the [nine-syllable test](test_fixed_budget.py) with the synthetic reference `ab cd efghi`. Its eight gap scores, on a scale of 60, are `60 12 9 6 9 20 15 60`. Strict dips at gaps 4 and 7 set the budget to two. Only gaps 2 through 7 are eligible.

| Rank | Cuts | Cost | Segmentation | Exact reference words |
| ---: | --- | ---: | --- | ---: |
| 0 | 2, 4 | 12 + 6 | `ab cd efghi` | 3 |
| 1 | 3, 5 | 9 + 9 | `abc de fghi` | 0 |

Both solutions cost 18. One gets all three words right. The other misses all three. If I pick between them at random with equal probability, I recover 1.5 words on average. This example leaves the [reported corpus results](README.md) unchanged. Measuring the effect on those results would require the original per-utterance scores.

## Try the second solution

Pass the budget and eligible integer costs to [ties.py](ties.py). The command also reports how many optima contain each gap.

```sh
python3 ties.py 2 12 9 6 9 20 15 --rank 1
python3 -m unittest -v test_ties
```

A word needs both endpoints and no internal cut. Multiplying boundary frequencies gives the wrong answer for `cd`. Each endpoint occurs half the time. They always occur together, so the chance of recovering `cd` is 1/2. Multiplying would give 1/4.

```python
from fractions import Fraction
from ties import OptimalCuts

result = OptimalCuts([12, 9, 6, 9, 20, 15], 2)
print(result.cuts_at(0))                           # (2, 4)
print(result.boundary_counts())                    # (1, 1, 1, 1, 0, 0)
print(Fraction(result.word_count(2, 4, 9), result.count))  # 1/2
```

## Counting without listing the solutions

For each prefix and cut budget, store the cheapest attainable cost and the number of ways to attain it. Including the last gap excludes its neighbor. Skipping the gap leaves the preceding prefix intact. When the costs tie, add both counts because the two sets of solutions are disjoint. Repeat on the reversed costs to get the suffix table.

To count a word, force its endpoints, exclude their neighbors and forbid cuts inside the word. Utterance edges consume no cuts. Split the remaining budget between the left and right sides. Whenever their minimum costs plus the forced cost equal the global minimum, multiply the two counts and add that product to the total. A single boundary uses the same calculation with one forced cut.

To retrieve a solution by rank, try taking each gap before skipping it. The suffix table gives the size of the entire block of optimal solutions starting with that cut. Subtract the block size to skip it, or take the cut and continue with the same rank. A uniform integer from `range(result.count)` therefore picks a uniform optimum. The study's [random control](METHODS.md) instead samples all feasible spaced sets.

For *m* eligible gaps and a budget *k*, the two tables and all boundary counts use O((*m* + 1)(*k* + 1)) integer operations and space. A word query takes O(*k* + 1) operations and a rank lookup takes O(*m* + 1). Integer sizes grow with the scores and the number of optima.

[Tests](test_ties.py) enumerate all solutions on 15,172 small inputs and compare every rank, boundary count and possible span. They also check a flat 200-gap instance with 60 cuts. Removing one required spacer between each successive pair gives exactly $\binom{141}{60}$ optimal solutions, more than $10^{40}$.
