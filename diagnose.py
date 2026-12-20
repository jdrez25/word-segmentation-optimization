"""Summarize word recovery and natural-order boundary scores without retaining any transcript text."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

from fixed_budget import read_corpus, strict, spaced, constrained, unrestricted, fit, spans

buckets = ["1-3", "4-5", "6-8", "9+"]


def analyze(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected["sha256"]:
        raise ValueError(f"Input differs from the fixed-budget run for {path.name}")
    turns, dropped = read_corpus(path)
    assert dict(dropped) == expected["rejected"]
    if not turns:
        raise ValueError(f"No valid utterances in {path.name}")
    scores, _ = fit(s for s, _ in turns)
    length = {b: Counter() for b in buckets}
    word = {"mono": Counter(), "multi": Counter()}
    exact_length = defaultdict(Counter)
    # A is strict, C requires spacing, and D permits adjacent cuts.
    for s, g in turns:
        n = len(s)
        p = tuple(scores[x] for x in pairwise(s))
        a = strict(p)
        k = len(a)
        c = constrained(p[1:-1], k)
        d = unrestricted(p[1:-1], k)
        assert spaced(a) and spaced(c) and len(c) == len(d) == k
        assert all(2 <= z <= n - 2 for z in (*a, *c, *d))
        G = spans(n, g)
        A = spans(n, a) & G
        C = spans(n, c) & G
        D = spans(n, d) & G
        gold = set(g)
        ag, cg, dg = (gold.intersection(cuts) for cuts in (a, c, d))
        gains, losses = D - C, C - D
        assert not any(y - x == 1 for x, y in C) or n == 1
        exact_length[n].update(dict(gold=len(g), hits=len(ag), cuts=k))
        t = length[buckets[(n >= 4) + (n >= 6) + (n >= 9)]]
        t.update(
            dict(
                turns=1,
                gold=len(g),
                hits=len(ag),
                cuts=k,
                eligible=sum(2 <= u <= n - 2 for u in g),
                hits_C=len(cg),
                hits_D=len(dg),
                word_A=len(A),
                word_C=len(C),
                word_D=len(D),
                net=len(D) - len(C),
                gains=len(gains),
                losses=len(losses),
                turns_at_least_two=int(k >= 2),
                changed=int(c != d),
                improved=int(len(D) > len(C)),
                worse=int(len(C) > len(D)),
                same_exact_count=int(c != d and len(D) == len(C)),
                both_gained_lost=int(bool(gains) and bool(losses)),
                any_gain=int(bool(gains)),
                any_loss=int(bool(losses)),
                turns_with_equal_hits=int(c != d and len(cg) == len(dg)),
                net_if_equal_hits=(len(D) - len(C)) if len(cg) == len(dg) else 0,
                gain_boundary=len(dg - cg),
                loss_boundary=len(cg - dg),
                singleton_syllable=int(n == 1),
            )
        )
        for span in G:
            w = word["mono" if span[1] - span[0] == 1 else "multi"]
            w.update(
                dict(
                    tokens=1,
                    exact_C=int(span in C),
                    exact_D=int(span in D),
                    gains=int(span in gains),
                    losses=int(span in losses),
                    shared=int(span in C and span in D),
                    neither=int(span not in C and span not in D),
                    net=int(span in D) - int(span in C),
                )
            )
    totals = pool(length.values())
    for meth, word_key, hit_key in [
        ("A", "word_A", "hits"),
        ("C", "word_C", "hits_C"),
        ("D", "word_D", "hits_D"),
    ]:
        r = expected["rules"][meth]
        assert [totals[k] for k in ("turns", "cuts", "gold", hit_key, word_key)] == [
            r[k] for k in ("turns", "predictions", "true_boundaries", "hits", "exact_words")
        ]
    assert totals["net"] == expected["comparisons"]["D_minus_C"]["exact_word_delta"]
    assert totals["changed"] == expected["comparisons"]["D_minus_C"]["changed_turns"]
    assert totals["turns_at_least_two"] == expected["turns_k_ge_2"]
    assert (
        totals["net"] == totals["gains"] - totals["losses"] == totals["word_D"] - totals["word_C"]
    )
    assert totals["changed"] == sum(totals[k] for k in ("improved", "worse", "same_exact_count"))
    # If every pair of predictions agrees, neither length delta is stored in JSON.
    changes = expected["comparisons"]["D_minus_C"]
    for group, key in (("mono", "one_syllable_word_delta"), ("multi", "longer_word_delta")):
        assert not totals["changed"] or key in changes
        assert word[group]["net"] == changes.get(key, 0)
    assert word["mono"]["exact_C"] == totals["singleton_syllable"]
    sums = pool(word.values())
    assert sums["tokens"] == totals["gold"] + totals["turns"]
    assert sums["losses"] == totals["losses"] and sums["gains"] == totals["gains"]
    # Keep the CSV columns stable even when a small input leaves a bin empty.
    for groups in (length, word):
        columns = pool(groups.values()).keys()
        for group in groups.values():
            for key in columns:
                group.setdefault(key, 0)
    return length, word, exact_length


def pool(items):
    t = Counter()
    for i in items:
        t.update(i)
    return t


def add_rates(t):
    d = dict(t)
    if "hits" in d:
        d["precision"] = t["hits"] / t["cuts"] if t["cuts"] else None
        d["recall"] = t["hits"] / t["gold"] if t["gold"] else None
        d["f1"] = 2 * t["hits"] / (t["cuts"] + t["gold"]) if t["cuts"] + t["gold"] else None
        d["misses"] = t["gold"] - t["hits"]
    else:
        d["C_rec"] = t["exact_C"] / t["tokens"] if t["tokens"] else None
        d["D_rec"] = t["exact_D"] / t["tokens"] if t["tokens"] else None
        d["delta_pp"] = 100 * t["net"] / t["tokens"] if t["tokens"] else None
    return d


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("--check", type=Path, default=Path("fixed_budget.json"))
    cli.add_argument("--out", type=Path, default=Path("diagnostics"))
    args = cli.parse_args()
    if not __debug__:
        cli.error("Run without -O so assertions are enabled.")
    args.out.mkdir(parents=True, exist_ok=True)
    reference = json.loads(args.check.read_text(encoding="utf-8"))
    data = {}
    for lang, code in [("English", "en"), ("German", "de")]:
        data[lang] = analyze(args.raw / code / f"{lang}-syl.txt", reference[lang])
    # Compare boundary recall under a common mix of utterance lengths.
    # Only positive-mass bins in both languages can supply both conditional recalls.
    sensitivity = {}
    for idx, label in [(0, "length_bands"), (2, "exact_length")]:
        left, right = (data[lang][idx] for lang in ("English", "German"))
        common = sorted(k for k in set(left) & set(right) if left[k]["gold"] and right[k]["gold"])
        if not common:
            sensitivity[label] = None
            continue
        denominator = sum(left[k]["gold"] + right[k]["gold"] for k in common)
        weights = {k: (left[k]["gold"] + right[k]["gold"]) / denominator for k in common}
        assert abs(sum(weights.values()) - 1) < 1.0e-9
        effect = {}
        for lang, vec in [("English", left), ("German", right)]:
            n_gold = sum(vec[k]["gold"] for k in common)
            baseline = sum(vec[k]["hits"] for k in common) / n_gold
            standard = sum(weights[k] * vec[k]["hits"] / vec[k]["gold"] for k in common)
            effect[lang] = dict(
                gold=n_gold,
                excluded=sum(z["gold"] for z in vec.values()) - n_gold,
                original_on_common=baseline,
                standardized=standard,
            )
        sensitivity[label] = dict(
            common=common,
            total_gold=denominator,
            results=effect,
            original_gap_pp=100
            * (effect["German"]["original_on_common"] - effect["English"]["original_on_common"]),
            standardized_gap_pp=100
            * (effect["German"]["standardized"] - effect["English"]["standardized"]),
        )
    (args.out / "length_standardization.json").write_text(json.dumps(sensitivity, indent=2) + "\n")
    data["Combined"] = [
        {k: pool(data[lang][i][k] for lang in ("English", "German")) for k in data["English"][i]}
        for i in [0, 1]
    ]
    entries = {}
    for i, label in enumerate(["length", "word_type"]):
        entries[label] = []
        for lang, sets in data.items():
            items = sets[i]
            for k, v in list(items.items()) + [("All", pool(items.values()))]:
                entries[label].append({"language": lang, "group": k, **add_rates(v)})
        with (args.out / f"{label}.csv").open("w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=entries[label][0])
            out.writeheader()
            out.writerows(entries[label])
    (args.out / "metrics.json").write_text(json.dumps(entries, indent=2) + "\n")


if __name__ == "__main__":
    main()
