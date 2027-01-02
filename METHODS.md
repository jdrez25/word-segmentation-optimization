# Methods and reproduction

[Back to the results](README.md)

## Paper and Python analysis

In *Word Order and the Limits of Statistical Segmentation* (LING 2700, University of Pennsylvania), I asked whether changing word order helped a learner find word boundaries. The learner cuts where the probability of the next syllable is strictly lower than both neighboring probabilities. That rule prevents two cuts from being neighbors. In the Python follow-up I asked how many whole words the learner misses because of it.

The paper and this repository use the same 28,353 English and 9,378 German utterances. In recorded order, the original rule found 17,449 of 68,286 English boundaries and 8,748 of 27,646 German boundaries. The recorded-order scores match Table 2 of the paper.

### Word order

Each entry below is 100 times the difference between recorded boundary F1 and mean shuffled boundary F1. A positive value favors recorded order. The denominator counts all occurrences of the first syllable, including those at the end of a turn.

| Sample | Shuffle within each utterance | Paper, Table 3 (pp) | Python run (pp) |
| --- | --- | ---: | ---: |
| English | Free | 2.125 | 2.129 |
| English | Equal syllable length | 1.055 | 1.085 |
| German | Free | 2.779 | 2.799 |
| German | Equal syllable length | 0.293 | 0.273 |

The paper used 99 draws per language and condition. Appendix A describes the browser implementation and the seed for each draw. In [segment.py](segment.py), I used 999 draws per language and condition with NumPy, starting from seed 2700 and indexing by language, condition and draw. The [saved summaries](results/order/summary.json) belong to that second run. The 99 draws for rule B below concern cut placement, a different experiment.

### Held-out utterances

In the paper, two turns with the same syllables in different orders went into the same fold. In [unseen.py](unseen.py), they can go into different folds. Only identical ordered sequences must stay together. I tried two ways of handling a pair I’d never seen in training. I either skipped the three-pair window containing it or gave the pair a probability of zero. The [fold results](results/unseen.json) show what changed on held-out utterances. The paper also varied word order separately in training and testing and checked which turns moved and which pairs were familiar. The scripts here don’t reproduce all the comparisons in Tables 5–7.

### Fixed number of cuts

The **951** additional exact words compare D with C below. Against the original local rule A, D recovered 820 more words (20,995 versus 20,175). Neither comparison measures how well children learn words.

## Choosing the cuts

For each language, [fit](fixed_budget.py#L39-L51) scores a gap between syllables `a` and `b` as `count(a,b) / count(a)`. The denominator includes final occurrences of `a`. Pairs never cross an utterance boundary.

A strict local minimum has a lower score than both neighbors. This rule excludes the first and last gap, and two adjacent gaps can never both qualify. The number of strict minima sets each utterance's budget *k*. All four methods use the same eligible gaps.

| Output key | Rule |
| --- | --- |
| A | Pick the strict minima. |
| B | Sample *k* nonadjacent gaps uniformly, with 99 draws per language. |
| C | Minimize total cost over *k* nonadjacent gaps. |
| D | Pick the *k* lowest costs with no spacing constraint. |

Why use a dynamic program for **C**? Picking the cheapest gap first can leave me with an expensive second cut. With costs `[2, 1, 2, 100]` and two cuts, choosing 1 blocks both 2s and forces a total of 101. The two 2s cost just 4.

In [constrained](fixed_budget.py#L64-L91), `F(i, j)` is the cheapest way to place *j* more cuts starting at index *i*. Skipping the gap advances one position. Taking it advances two.

```text
F(i, j) = min(F(i + 1, j), cost[i] + F(i + 2, j - 1))
```

The table stores costs. A forward pass takes a gap whenever doing so preserves the optimum. At the first position where optimal solutions differ, this picks the earlier one. With *m* eligible gaps and positive *k*, the table takes O(*mk*) integer operations and space, followed by O(*m*) reconstruction. Integer sizes depend on the common denominator.

### When rounding moves a boundary

Gap 2 is the first eligible position. For a two-cut example with costs `[0.20, 0.15, 0.10, 0.15]`, gaps (2, 4) and (3, 5) both cost 0.30. Floating-point addition makes the earlier pair slightly more expensive. The study computes integer costs directly from counts, preserving ties before the [equality check](fixed_budget.py#L85).

```python
from fixed_budget import constrained

print(constrained([0.20, 0.15, 0.10, 0.15], 2))  # (3, 5) with floats
print(constrained([4, 3, 2, 3], 2))              # (2, 4) on an exact scale of 20
```

## Other checks

- [Order controls](segment.py) refit the strict-minimum rule after shuffling whole words within each utterance. One control permutes freely. The other swaps only words of equal syllable length. Each language and control has 999 draws. The [summary](results/order/summary.json) also compares the two denominator conventions.
- [Error analysis](diagnose.py) counts gains and losses by utterance and word length and compares boundary recall under a common length distribution.
- [Held-out evaluation](unseen.py) keeps identical syllable sequences together across five folds per language. It tests the strict-minimum rule with two treatments of unseen transitions. The [fold results](results/unseen.json) address new sequences. Speakers can appear in multiple folds.

## Reproduce the corpus analysis

The [Phillips and Pearl corpora](https://github.com/lawphill/PhillipsPearl_Corpora/tree/e8e1401bad62bf36feada70b61add6b1b401e33b) derive from the Brent and Caroline collections. The original data are distributed separately. Use only inputs you have permission to access and keep them outside this repository.

The full run used Python 3.14.6 and NumPy 2.4.6. With those dependencies installed, point the driver to a directory containing `en/English-syl.txt` and `de/German-syl.txt`. Each line is one utterance. Spaces separate words and slashes separate syllables. The parser excluded one English line with an empty syllable.

```sh
python3 reproduce.py /path/to/authorized/data --out rerun
```

The [driver](reproduce.py) checks both input hashes, requires a fresh output directory, runs all four analyses and checks the resulting aggregates. It makes no network requests. To check an existing run again, use `python3 verify.py rerun`.
