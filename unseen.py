"""Group-held-out speech evaluation. Only aggregate records are written.

Repeated syllable sequences always go into the same fold, even if their
reference boundaries differ. These folds do not hold out speakers.
"""

from pathlib import Path
from collections import Counter, defaultdict
from itertools import accumulate, pairwise
import argparse
import hashlib
import json
import sys


def parse(path):
    rows = []
    skipped = 0
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        words = [w.split("/") for w in line.split()]
        if not words or any("" in w for w in words):
            skipped += 1
            continue
        stream = tuple(s for word in words for s in word)
        gold = frozenset(list(accumulate(map(len, words)))[:-1])
        rows.append((stream, gold))
    return rows, skipped


def group(stream):
    # No syllable contains whitespace, so the serialization is unambiguous.
    digest = hashlib.sha256(" ".join(stream).encode("utf8")).digest()
    return int.from_bytes(digest, "big") % 5


def fit(rows):
    unis, pairs = Counter(), Counter()
    for stream, _ in rows:
        unis.update(stream)
        pairs.update(pairwise(stream))
    assert sum(pairs.values()) == sum(unis.values()) - len(rows)
    return unis, pairs


def evaluate(trained, test):
    freq, pairs = trained
    counts = Counter()
    for stream, truth in test:
        counts["utterances"] += 1
        counts["gold"] += len(truth)
        counts["syllables"] += len(stream)
        counts["novel_syllables"] += sum(freq[a] == 0 for a in stream)
        # Score 0/1 for unseen prefixes. All other denominators include final uses of a.
        ratios = [(pairs[a, b], freq[a] or 1) for a, b in pairwise(stream)]
        counts["pairs"] += len(ratios)
        counts["novel_pairs"] += sum(v == 0 for v, _ in ratios)
        counts["utterances_with_novel_pair"] += int(any(v == 0 for v, _ in ratios))
        counts["novel_prefixes"] += sum(freq[a] == 0 for a in stream[:-1])
        for i in range(1, len(ratios) - 1):
            # Compare fractions by cross multiplication so ties never become dips.
            (a, b), (c, d), (e, f) = ratios[i - 1 : i + 2]
            gold = i + 1 in truth
            observed = bool(a and c and e)
            counts["eligible"] += 1
            counts["eligible_gold"] += gold
            counts["eligible_unseen_pair_in_window"] += not observed
            counts["eligible_gold_unseen_pair_in_window"] += gold and not observed
            if c * b < a * d and c * f < e * d:
                counts["zero_cuts"] += 1
                counts["zero_hits"] += gold
                if observed:
                    counts["abstain_cuts"] += 1
                    counts["abstain_hits"] += gold
                else:
                    # A strict dip involving any unseen pair must have unseen center
                    # and both flanking pairs observed under the zero policy.
                    assert a and e and c == 0
                    counts["novel_dip_cuts"] += 1
                    counts["novel_dip_hits"] += gold
    return counts


def summarize(cnt):
    ans = {
        key: cnt[key]
        for key in (
            "utterances",
            "gold",
            "syllables",
            "pairs",
            "eligible",
            "eligible_gold",
            "novel_syllables",
            "novel_pairs",
            "novel_prefixes",
            "utterances_with_novel_pair",
            "eligible_unseen_pair_in_window",
            "eligible_gold_unseen_pair_in_window",
        )
    }
    for key, denom in (
        ("novel_syllables", "syllables"),
        ("novel_pairs", "pairs"),
        ("novel_prefixes", "pairs"),
        ("utterances_with_novel_pair", "utterances"),
        ("eligible_unseen_pair_in_window", "eligible"),
        ("eligible_gold_unseen_pair_in_window", "eligible_gold"),
    ):
        ans[key + "_rate"] = cnt[key] / cnt[denom] if cnt[denom] else None
    for m in ("zero", "abstain", "novel_dip"):
        n, h, g = cnt[m + "_cuts"], cnt[m + "_hits"], cnt["gold"]
        ans[m] = {"cuts": n, "hits": h, "false_cuts": n - h, "precision": h / n if n else None}
        if m != "novel_dip":
            ans[m].update(
                missed=g - h, recall=h / g if g else None, f1=2 * h / (n + g) if n + g else None
            )
    for k in ("hits", "cuts", "false_cuts"):
        assert ans["zero"][k] == ans["abstain"][k] + ans["novel_dip"][k]
    return ans


def run(path, expected=None):
    rows, skipped = parse(path)
    if not rows:
        raise ValueError(f"No valid utterances in {path.name}")
    ref = summarize(evaluate(fit(rows), rows))
    if expected is not None:
        assert (
            ref["utterances"],
            ref["gold"],
            ref["zero"]["cuts"],
            ref["zero"]["hits"],
        ) == expected
    assert ref["zero"] == ref["abstain"]
    assignments, labels = {}, defaultdict(set)
    for stream, gold in rows:
        labels[stream].add(gold)
        assignments[stream] = group(stream)
    pooled = Counter()
    folds = []
    for fold in range(5):
        train = [r for r in rows if assignments[r[0]] != fold]
        test = [r for r in rows if assignments[r[0]] == fold]
        train_seqs = {s for s, g in train}
        test_seqs = {s for s, g in test}
        assert train_seqs.isdisjoint(test_seqs)
        assert len(train_seqs) + len(test_seqs) == len(assignments)
        cnt = evaluate(fit(train), test)
        pooled.update(cnt)
        folds.append(
            dict(
                fold=fold,
                train_n=len(train),
                test_n=len(test),
                train_types=len(train_seqs),
                test_types=len(test_seqs),
                overlap=len(train_seqs & test_seqs),
                test=summarize(cnt),
            )
        )
    assert sum(f["test_types"] for f in folds) == len(assignments)
    for k in ("utterances", "syllables", "pairs", "eligible", "eligible_gold", "gold"):
        assert pooled[k] == ref[k]
    return dict(
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        rejected=skipped,
        unique_sequences=len(assignments),
        ambiguous_sequences=sum(len(variants) > 1 for variants in labels.values()),
        reference=ref,
        pooled=summarize(pooled),
        folds=folds,
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to keep checks enabled.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("--output", type=Path, default=Path("unseen.json"))
    p.add_argument(
        "--check", type=Path, help="Cross-check the in-sample baseline against fixed_budget.json"
    )
    opts = p.parse_args()
    checks = json.loads(opts.check.read_text(encoding="utf-8")) if opts.check else None
    results = dict(
        python=sys.version.split()[0],
        fold_rule="SHA-256 of space-joined UTF-8 syllables, full unsigned big-endian integer mod 5",
        unseen_score="zero, including for unseen prefixes",
        abstain_rule="skip candidate if any of its three pairs has zero training count",
    )
    for lang, name in [("en", "English"), ("de", "German")]:
        path = opts.raw / lang / f"{name}-syl.txt"
        expected = None
        if checks is not None:
            if hashlib.sha256(path.read_bytes()).hexdigest() != checks[name]["sha256"]:
                p.error(f"{name} input differs from the baseline.")
            baseline = checks[name]["rules"]["A"]
            expected = tuple(
                baseline[key] for key in ("turns", "true_boundaries", "predictions", "hits")
            )
        r = run(path, expected)
        results[lang] = r
        print(lang, r["unique_sequences"], r["ambiguous_sequences"])
        print(
            "Pooled F1 with zero scores and abstention",
            r["pooled"]["zero"]["f1"],
            r["pooled"]["abstain"]["f1"],
        )
        print(
            [
                (f["test_n"], f["test_types"], f["test"]["zero"]["f1"], f["test"]["abstain"]["f1"])
                for f in r["folds"]
            ]
        )
    opts.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
