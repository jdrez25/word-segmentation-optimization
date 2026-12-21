# Word segmentation with a fixed number of cuts

Two algorithms placed **27,484 word boundaries** each. Allowing neighboring cuts yielded **9 more correct boundaries** and **951 more complete words** across 37,731 English and German utterances.

[Read the optimizer](fixed_budget.py#L64-L88) · [See the tie-breaking test](test_fixed_budget.py#L20-L37) · [Inspect the counts](results/diagnostics/length.csv)

## How can both numbers be right?

Consider seven syllables, written as letters. Each method gets two cuts. The spaces below show the resulting word boundaries.

| Method | Segmentation | Correct cuts | Exact words |
| --- | --- | ---: | --- |
| Reference | `ab c de f g` | — | — |
| Require spacing | `ab cde fg` | 2 | `ab` |
| Allow adjacent cuts | `ab c defg` | 2 | `ab`, `c` |

Both predictions get two boundaries right. Moving the second cut from after **e** to after **c** isolates a whole word. A boundary score gives both predictions equal credit. An exact word requires both endpoints and no extra cut inside.

## Run it locally

From the repository root, with Python 3.10 or newer and assertions enabled, run

```sh
python3 verify.py
```

This runs the example and shows how rounding can change which tied solution the optimizer returns. It compares the solvers with exhaustive search on **15,172** small inputs, then checks the saved counts from 3,996 shuffles and ten held-out folds. It needs only the standard library.

Run `python3 -m unittest -v` for 17 regression tests. Fifteen use the standard library. Two test the NumPy shuffle implementation.

## What happens when two solutions tie?

The earliest optimum can make a word look certain. In a [nine-syllable example](TIES.md), two segmentations have exactly the same cost. One recovers all three reference words. The other recovers none. The tie analysis counts how often each boundary and exact word occurs across all optimal segmentations, without listing them.

## What changed in the study?

The two optimizers used identical scores, eligible positions and cut counts in each utterance. The only difference was whether cuts could be adjacent.

| Measure | Spacing required | Adjacent cuts allowed | Net change |
| --- | ---: | ---: | ---: |
| Correct boundaries | 26,202 | 26,211 | +9 |
| Exact one-syllable words | 5,800 | 7,363 | +1,563 |
| Exact longer words | 14,244 | 13,632 | −612 |
| **All exact words** | **20,044** | **20,995** | **+951** |

Allowing adjacent cuts gained 1,503 correct boundary positions and lost 1,494. It helped on one-syllable words at the expense of longer words. Of the 1,647 utterances where the predictions changed, 1,325 had the same number of correct boundaries under both methods. Those utterances accounted for **862 of the 951** additional words on net.

Each recovered word counts once. The [breakdown by word length](results/diagnostics/word_type.csv) shows what changes if short and long words matter differently. These counts measure recovery in the same corpora used to fit the scores.

## Read the code

| File | What to look for |
| --- | --- |
| [fixed_budget.py](fixed_budget.py#L64-L88) | A backward pass computes minimum costs. A forward pass recovers the earliest optimal cuts. |
| [ties.py](ties.py) | Counts all optimal solutions and retrieves any one by rank. |
| [diagnose.py](diagnose.py) | Counts which boundaries and words each method gains or loses. |
| [segment.py](segment.py) | Permutes words within utterances and refits the transition scores on each draw. |
| [unseen.py](unseen.py) | Keeps identical syllable sequences together in five held-out folds per language. |

[Methods and reproduction instructions](METHODS.md) cover the objective, the [floating-point example](test_fixed_budget.py#L20-L37), and the original data requirements. The repository includes aggregate results and synthetic examples. The speech corpora are distributed separately.
