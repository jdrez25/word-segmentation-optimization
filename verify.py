"""Run a synthetic example and check the published aggregates without raw speech."""

import argparse
import csv
import json
import math
import statistics
from itertools import pairwise
from pathlib import Path

import fixed_budget as fb


def example():
    # Each letter is a syllable. The other six turns are single syllables.
    stream = tuple("abcdefg")
    gold = (2, 3, 5, 6)
    scores, scale = fb.fit([stream] + [(x,) for x in "bbbcce"])
    costs = [scores[pair] for pair in pairwise(stream)]
    k = len(fb.strict(costs))
    print("Synthetic words     ab c de f g")
    print(f"Transition costs    {costs} / {scale}")
    for rule, solver in [("Spaced", fb.constrained), ("Free", fb.unrestricted)]:
        cuts = solver(costs[1:-1], k)
        hits, exact, _ = fb.measure(cuts, costs, set(gold), fb.spans(len(stream), gold))
        words = ["".join(stream[i:j]) for i, j in sorted(fb.spans(len(stream), cuts))]
        unit = "word" if exact == 1 else "words"
        print(f"{rule:<19} {' '.join(words):14} {hits} correct boundaries, {exact} exact {unit}")

    costs = [4, 3, 2, 3]
    rounded = fb.constrained([v / 20 for v in costs], 2)
    exact_cuts = fb.constrained(costs, 2)
    print(f"Two ways to spend 0.30: floats choose {rounded}, exact costs choose {exact_cuts}.")


def same(x, y):
    assert math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-10), (x, y)


def check_draw_score(path, row, column, expected):
    # segment.py writes full-precision ratios and leaves undefined scores blank.
    raw = row.get(column)
    where = f"{path}, draw {row['draw']}, {column}"
    try:
        actual = None if raw == "" else float(raw)
    except (TypeError, ValueError) as exc:
        raise AssertionError(f"{where}: invalid score {raw!r}") from exc
    assert actual == expected, f"{where}: expected {expected}, got {raw!r}"


def check_draws(path, natural, control, draws):
    with path.open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    assert [int(row["draw"]) for row in rows] == list(range(draws)), path
    for den in ("all", "outgoing"):
        values = []
        for row in rows:
            gold, cuts, hits = (int(row[f"{den}_{k}"]) for k in ("gold", "cuts", "hits"))
            assert gold == natural[den]["gold"] and 0 <= hits <= min(cuts, gold)
            check_draw_score(path, row, f"{den}_precision", hits / cuts if cuts else None)
            check_draw_score(path, row, f"{den}_recall", hits / gold if gold else None)
            f1 = 2 * hits / (gold + cuts)
            check_draw_score(path, row, f"{den}_f1", f1)
            values.append(f1)
        stats = control[den]
        avg = statistics.mean(values)
        same(avg, stats["mean"])
        same(100 * (natural[den]["f1"] - avg), stats["effect_pp"])
        same(100 * statistics.stdev(values) / math.sqrt(draws), stats["se_pp"])
        quantiles = statistics.quantiles(values, n=40, method="inclusive")
        same(quantiles[0], stats["q95"][0])
        same(quantiles[-1], stats["q95"][1])
    return len(rows)


def check_folds(held):
    folds = held["folds"]
    pooled = held["pooled"]
    assert [f["fold"] for f in folds] == list(range(5))
    assert all(f["overlap"] == 0 for f in folds)
    assert sum(f["test_types"] for f in folds) == held["unique_sequences"]
    assert sum(f["test_n"] for f in folds) == pooled["utterances"]
    for key in ("gold", "pairs", "eligible", "utterances"):
        assert sum(f["test"][key] for f in folds) == pooled[key] == held["reference"][key]
    for policy in ("zero", "abstain"):
        scores = pooled[policy]
        for key in ("hits", "cuts"):
            assert sum(f["test"][policy][key] for f in folds) == scores[key]
        same(scores["f1"], 2 * scores["hits"] / (scores["cuts"] + pooled["gold"]))


def verify(base):
    def read(name):
        return json.loads((base / name).read_text(encoding="utf-8"))

    fixed = read("fixed_budget.json")
    order = read("order/summary.json")
    unseen = read("unseen.json")
    with (base / "diagnostics/length.csv").open(newline="", encoding="utf-8") as fp:
        totals = {r["language"]: r for r in csv.DictReader(fp) if r["group"] == "All"}
    with (base / "diagnostics/word_type.csv").open(newline="", encoding="utf-8") as fp:
        words = {(r["language"], r["group"]): r for r in csv.DictReader(fp)}

    assert fixed["enumeration_cases"] == 15172 and order["draws"] == 999
    checked = 0
    for code, language in [("en", "English"), ("de", "German")]:
        study, controls, held = fixed[language], order[code], unseen[code]
        assert study["sha256"] == controls["sha256"] == held["sha256"]
        a = study["rules"]["A"]
        natural = controls["natural"]["all"]
        # Independent integer and NumPy implementations must agree on strict dips.
        assert a["predictions"] == natural["cuts"] == held["reference"]["zero"]["cuts"]
        assert a["hits"] == natural["hits"] == held["reference"]["zero"]["hits"]
        assert a["true_boundaries"] == natural["gold"] == held["reference"]["gold"]
        assert a["exact_words"] == natural["word_scores"]["exact"]
        same(a["macro_word_precision"], natural["word_scores"]["mean_precision"])
        same(a["macro_word_recall"], natural["word_scores"]["mean_recall"])
        same(a["boundary_f1"], natural["f1"])
        assert natural["hits"] <= natural["capacity"] <= natural["eligible"] <= natural["gold"]
        for policy in ("free", "matched"):
            checked += check_draws(
                base / "order" / f"{code}_{policy}.csv",
                controls["natural"],
                controls[policy],
                order["draws"],
            )
        check_folds(held)

        row = totals[language]
        for method in ("C", "D"):
            score = study["rules"][method]
            assert score["predictions"] == a["predictions"] == int(row["cuts"])
            assert score["hits"] == int(row["hits_" + method])
            assert score["exact_words"] == int(row["word_" + method])
        changes = study["comparisons"]["D_minus_C"]
        for group, key in [("mono", "one_syllable_word_delta"), ("multi", "longer_word_delta")]:
            detail = words[language, group]
            assert (
                changes[key]
                == int(detail["net"])
                == int(detail["exact_D"]) - int(detail["exact_C"])
            )

    total = totals["Combined"]
    for key in (
        "turns",
        "cuts",
        "hits_C",
        "hits_D",
        "word_C",
        "word_D",
        "gains",
        "losses",
        "gain_boundary",
        "loss_boundary",
        "turns_with_equal_hits",
        "net_if_equal_hits",
    ):
        assert int(total[key]) == int(totals["English"][key]) + int(totals["German"][key]), key
    assert (
        int(total["hits_D"]) - int(total["hits_C"])
        == int(total["gain_boundary"]) - int(total["loss_boundary"])
        == 9
    )
    assert (
        int(total["word_D"]) - int(total["word_C"])
        == int(total["gains"]) - int(total["losses"])
        == 951
    )
    for group, expected in (("mono", 1563), ("multi", -612)):
        assert sum(int(words[lang, group]["net"]) for lang in ("English", "German")) == expected
        assert int(words["Combined", group]["net"]) == expected
    assert int(total["turns_with_equal_hits"]) == 1325 and int(total["net_if_equal_hits"]) == 862
    assert int(total["turns"]) == 37731 and int(total["cuts"]) == 27484
    print(f"{checked:,} shuffle draws and 10 held-out folds checked.")
    print(f"{int(total['turns']):,} utterances, {int(total['cuts']):,} cuts per method")
    for label, key in [("Correct boundaries", "hits"), ("Exact words", "word")]:
        before, after = (int(total[key + "_" + method]) for method in ("C", "D"))
        print(f"{label:<19} {before:,} -> {after:,} ({after - before:+,})")
    print(
        f"Net word gain where boundary hits stayed constant: {int(total['net_if_equal_hits']):+,}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to keep checks enabled.")
    example()
    print(f"\n{fb.self_test():,} optimizer checks passed against exhaustive search.")
    verify(args.results)
