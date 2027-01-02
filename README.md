# Word Order and the Limits of Statistical Segmentation

I thought a learner would find more word boundaries if I broke up familiar phrases. I shuffled the words in each utterance and fit the learner again. Its boundary F1 fell in both English and German.

In my LING 2700 paper at Penn, shuffling the German sample lowered boundary F1 by **2.78 percentage points** on average. When I swapped only words with the same number of syllables, the difference fell to **0.29 points**. That second shuffle leaves every true boundary in place. It also changes fewer utterances, so the comparison alone can’t tell us how much of the difference comes from word length.

[Compare the paper with the Python analysis](METHODS.md#paper-and-python-analysis) · [Check the shuffle results](results/order/summary.json)

## What happens if two boundaries can be neighbors?

In *yellow toy wagon*, the original learner can never recover *toy*. The transition before *toy* would have to be less likely than the one after it, and the one after it would have to be less likely than the one before it.

I wrote two optimizers and gave each the same number of cuts per utterance. Only one could put two cuts next to each other. Each placed **27,484 cuts** across **37,731 utterances**. In sample, allowing adjacent cuts gave me **9 more correct boundaries** and **951 more whole words** on net. I checked the word lengths. The optimizer recovered 1,563 more one-syllable words and 612 fewer longer words.

[Read the optimizer](fixed_budget.py#L64-L91) · [See the tie-breaking test](test_fixed_budget.py#L20-L37) · [Inspect the counts](results/diagnostics/length.csv)

## How can both numbers be right?

Consider seven syllables, written as letters. Each method gets two cuts. The spaces below show the resulting word boundaries.

| Method | Segmentation | Correct cuts | Exact words |
| --- | --- | ---: | --- |
| Reference | `ab c de f g` | — | — |
| Require spacing | `ab cde fg` | 2 | `ab` |
| Allow adjacent cuts | `ab c defg` | 2 | `ab`, `c` |

Both predictions get two boundaries right. Moving the second cut from after **e** to after **c** isolates a whole word. A boundary score gives both predictions equal credit. An exact word requires both endpoints and no extra cut inside.

## What if the learner has never seen a pair of syllables?

I tested the original learner on [five held-out folds per language](results/unseen.json). I kept every copy of the same syllable sequence in one fold. A speaker could still appear in several folds.

Suppose the learner has seen `ab` and `cd` but never `bc`. In `abcd`, giving `bc` a probability of zero puts a cut between **b** and **c**. Skipping any window with an unfamiliar pair leaves the four syllables together.

In English, the zero rule added 4,600 cuts. Of those, 4,563 landed on true boundaries. Across the five folds, boundary F1 rose from **27.05% to 36.45%** in English and from **29.65% to 42.63%** in German. These scores compare two ways to handle unfamiliar pairs. The adjacent-cut experiment above used the training data for scoring.

## Run it locally

From the repository root, with Python 3.10 or newer and assertions enabled, run

```sh
python3 verify.py
```

This runs the example and shows how rounding can change which tied solution the optimizer returns. It compares the solvers with exhaustive search on **15,172** small inputs, then checks the saved counts from 3,996 shuffles and ten held-out folds in the Python analysis. For each shuffle, it recalculates precision, recall and F1 from the counts under both denominator conventions. It needs only the standard library.

The verifier also checks movement counts, held-out scores, fixed-budget comparisons and agreement between the CSV and JSON diagnostics. It recalculates standardized recall by length band. For exact lengths, only the language summaries are saved, so it checks the reported difference between them.

I also [tested the verifier](test_analysis.py). I changed one statistic at a time in a copy of the results and left the underlying counts alone. The verifier caught all eight changes.

Run `python3 -m unittest -v` for the regression suite. The two shuffle tests need NumPy. The other tests use the standard library.

## What happens when two solutions tie?

The earliest optimum can make a word look certain. In a [nine-syllable example](TIES.md), two segmentations have exactly the same cost. One recovers all three reference words. The other recovers none. The tie analysis counts how often each boundary and exact word occurs across all optimal segmentations, without listing them.

## Which words did the optimizer recover?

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
| [fixed_budget.py](fixed_budget.py#L64-L91) | A backward pass computes minimum costs. A forward pass recovers the earliest optimal cuts. |
| [ties.py](ties.py) | Counts all optimal solutions and retrieves any one by rank. |
| [diagnose.py](diagnose.py) | Counts which boundaries and words each method gains or loses. |
| [segment.py](segment.py) | Permutes words within utterances and refits the transition scores on each draw. |
| [unseen.py](unseen.py) | Keeps identical syllable sequences together in five held-out folds per language. |

[Methods and reproduction instructions](METHODS.md) cover the objective, the [floating-point example](test_fixed_budget.py#L20-L37), and the original data requirements. The repository includes aggregate results and synthetic examples. The speech corpora are distributed separately.
