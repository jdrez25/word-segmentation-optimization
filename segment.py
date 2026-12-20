"""Evaluate order controls on prepared speech corpora. No transcript text is written."""

import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

SEED = 2700


def inputs(root, lang, repair=False):
    path = root / lang / ("English-syl.txt" if lang == "en" else "German-syl.txt")
    rows, omitted = [], 0
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        tokens = line.split()
        if repair and tokens and tokens[-1].endswith("/"):
            tokens[-1] = tokens[-1][:-1]
        words = [tuple(w.split("/")) for w in tokens]
        if not words or any("" in w for w in words):
            omitted += 1
            continue
        rows.append(words)
    return rows, omitted, hashlib.sha256(path.read_bytes()).hexdigest()


def shuffle_groups(words, word_counts, policy):
    """Batch disjoint within-turn groups by size for rng.permuted."""
    groups = {}
    movable = set()
    ends = word_counts.cumsum()
    for turn, (start, end) in enumerate(zip(ends - word_counts, ends)):
        bins = {}
        for i in range(start, end):
            key = 0 if policy == "free" else len(words[i])
            bins.setdefault(key, []).append(i)
        for group in bins.values():
            if len(group) < 2:
                continue
            groups.setdefault(len(group), []).append(group)
            if len({words[i] for i in group}) > 1:
                movable.add(turn)
    # Keep repeated forms in the draws, even when swapping them changes nothing.
    return [np.array(groups[k]) for k in sorted(groups)], len(movable)


def ratio(n, d):
    return n / d if d else None


class Corpus:
    def __init__(self, rows):
        if not rows or any(not row for row in rows):
            raise ValueError("Expected at least one utterance and at least one word per utterance.")
        words = [w for row in rows for w in row]
        self.n = len(rows)
        self.nw = np.array([len(r) for r in rows])
        self.wl = np.array([len(w) for w in words])
        self.start = self.wl.cumsum() - self.wl
        self.form = np.unique(["/".join(w) for w in words], return_inverse=True)[1]
        self.utterance = np.repeat(np.arange(len(rows)), self.nw)
        self.first_word = self.nw.cumsum() - self.nw
        self.length = np.add.reduceat(self.wl, self.first_word)
        syllables = [s for w in words for s in w]
        self.types, self.x = np.unique(syllables, return_inverse=True)
        self.freq = np.bincount(self.x)
        self.turn_end = np.zeros(len(syllables), bool)
        self.turn_end[self.length.cumsum() - 1] = True
        self.pair = np.flatnonzero(~self.turn_end)
        self.inside = self.pair[
            (self.pair > 0) & (~self.turn_end[self.pair - 1]) & (~self.turn_end[self.pair + 1])
        ]
        self.turn = np.repeat(np.arange(len(rows)), self.length)
        self.slot = np.arange(len(syllables))
        self.id = np.arange(len(words))
        self.counts = np.zeros(len(self.types) ** 2, dtype=np.int64)
        self.groups = {}
        self.movable = {}
        for policy in ["free", "matched"]:
            self.groups[policy], self.movable[policy] = shuffle_groups(words, self.nw, policy)

    def shuffle(self, policy, rng):
        order = self.id.copy()
        for g in self.groups[policy]:
            order[g] = rng.permuted(g, axis=1)
        # Permuting disjoint index groups preserves the exact multiset in each turn.
        assert (self.utterance[order] == self.utterance).all()
        assert np.all(np.bincount(order, minlength=len(order)) == 1)
        if policy == "matched":
            assert np.array_equal(self.wl[order], self.wl)
        changed = np.logical_or.reduceat(self.form[order] != self.form, self.first_word)
        return order, int(changed.sum())

    def run(self, order, detail=False):
        lens = self.wl[order]
        end = lens.cumsum()
        assert np.array_equal(end[self.nw.cumsum() - 1], self.length.cumsum())
        # Move each word as a block by mapping its new syllable slots to the original ones.
        source = self.slot + np.repeat(self.start[order] - (end - lens), lens)
        x = self.x[source]
        assert np.array_equal(np.bincount(x), self.freq)
        a, b = x[self.pair], x[self.pair + 1]
        key = a * len(self.types) + b
        np.add.at(self.counts, key, 1)
        numerator = np.zeros(len(x), dtype=np.int64)
        numerator[self.pair] = self.counts[key]
        self.counts[key] = 0
        # References have no effect on transition counts or cut selection.
        truth = np.zeros(len(x), bool)
        truth[end - 1] = True
        truth[self.turn_end] = False
        g = int(truth.sum())
        assert g == len(order) - self.n and len(key) == len(x) - self.n
        answer = {}
        j = self.inside
        for name, freq in [
            ("all", self.freq),
            ("outgoing", np.bincount(a, minlength=len(self.types))),
        ]:
            den = freq[x]
            # Exact integer cross-products compare neighboring rational scores.
            low_l = numerator[j] * den[j - 1] - numerator[j - 1] * den[j]
            low_r = numerator[j] * den[j + 1] - numerator[j + 1] * den[j]
            pred = np.zeros(len(x), bool)
            pred[j] = (low_l < 0) & (low_r < 0)
            d, h = int(pred.sum()), int(np.sum(pred & truth))
            res = dict(
                gold=g,
                cuts=d,
                hits=h,
                precision=ratio(h, d),
                recall=ratio(h, g),
                f1=ratio(2 * h, g + d),
            )
            if detail:
                # A greedy leftmost pass maximizes non-adjacent eligible true cuts.
                q = int(truth[j].sum())
                bound = np.zeros(len(x), bool)
                for i in j[truth[j]]:
                    bound[i] = not bound[i - 1]
                c = int(bound.sum())

                def per_turn(mask):
                    return np.bincount(self.turn[mask], minlength=self.n)

                hits = per_turn(pred & truth)
                cap = per_turn(bound)
                assert np.all(hits <= cap) and h <= c <= q <= g
                tied = int(np.sum(truth[j] & (low_l <= 0) & (low_r <= 0) & ~pred[j]))

                def word_scores(y):
                    # An exact word has two shared endpoints consecutive in the union.
                    union = np.flatnonzero(y | truth | self.turn_end)
                    both = ((y & truth) | self.turn_end)[union]
                    same = both & np.r_[True, both[:-1]]
                    good = np.bincount(self.turn[union[same]], minlength=self.n)
                    return dict(
                        exact=int(good.sum()),
                        mean_precision=float((good / (per_turn(y) + 1)).mean()),
                        mean_recall=float((good / self.nw).mean()),
                    )

                mask = self.nw > 1
                res.update(
                    eligible=q,
                    capacity=c,
                    edge_misses=g - q,
                    adjacency_loss=q - c,
                    residual=c - h,
                    tied_misses=tied,
                    other_eligible_misses=q - h - tied,
                    structural_miss_fraction=ratio(g - c, g - h),
                    recall_bound=ratio(c, g),
                    f1_bound=ratio(2 * c, c + g),
                    gap_count=len(self.pair),
                    all_split_f1=ratio(2 * g, g + len(self.pair)),
                    word_scores=word_scores(pred),
                    all_split_words=word_scores(~self.turn_end),
                    mean_recall=float(np.mean(hits[mask] / (self.nw[mask] - 1)))
                    if mask.any()
                    else None,
                )
            answer[name] = res
        return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "raw", type=Path, help="Path to the data/raw directory containing en and de"
    )
    parser.add_argument("--out", type=Path, default=Path("order_results"))
    parser.add_argument("--draws", type=int, default=999)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so assertions are enabled.")
    if args.draws < 2:
        parser.error("Use at least two draws to estimate shuffle variability.")
    args.out.mkdir(exist_ok=True, parents=True)
    summary = dict(
        seed=SEED,
        draws=args.draws,
        numpy=np.__version__,
        python=platform.python_version(),
        quantiles="linear",
        order_effect="natural minus control mean, pp",
    )
    for lang_idx, lang in enumerate(["en", "de"]):
        rows, skip, sha = inputs(args.raw, lang)
        if not rows:
            parser.error(f"{lang}: no valid utterances.")
        if not any(len(row) > 1 for row in rows):
            parser.error(
                f"{lang}: shuffle comparisons require at least one internal word boundary."
            )
        obj = Corpus(rows)
        natural = obj.run(obj.id, True)
        entry = dict(
            sha256=sha,
            rejected=skip,
            turns=obj.n,
            words=len(obj.id),
            syllables=len(obj.x),
            mono_words=int((obj.wl == 1).sum()),
            natural=natural,
        )
        if skip:
            alt = Corpus(inputs(args.raw, lang, True)[0])
            entry["repair_f1"] = alt.run(alt.id)["all"]["f1"]
        for idx, policy in enumerate(["free", "matched"]):
            records = []
            t = time.perf_counter()
            for i in range(args.draws):
                rng = np.random.default_rng([SEED, lang_idx, idx, i])
                order, changed = obj.shuffle(policy, rng)
                result = obj.run(order)
                row = dict(draw=i, changed_turns=changed)
                for denominator, values in result.items():
                    row.update({denominator + "_" + k: v for k, v in values.items()})
                records.append(row)
            with (args.out / (lang + "_" + policy + ".csv")).open("w", newline="") as fp:
                writer = csv.DictWriter(fp, fieldnames=records[0].keys())
                writer.writeheader()
                writer.writerows(records)
            moved = float(np.mean([r["changed_turns"] for r in records]))
            stats = dict(
                movable=obj.movable[policy],
                mean_changed=moved,
                changed_share=moved / obj.n,
                changed_of_movable=ratio(moved, obj.movable[policy]),
            )
            for denominator in ["all", "outgoing"]:
                f = np.array([r[denominator + "_f1"] for r in records])
                stats[denominator] = dict(
                    mean=float(f.mean()),
                    min=float(f.min()),
                    max=float(f.max()),
                    q95=np.quantile(f, [0.025, 0.975], method="linear").tolist(),
                    sd=float(f.std(ddof=1)),
                    se_pp=float(100 * f.std(ddof=1) / np.sqrt(len(f))),
                    effect_pp=float(100 * (natural[denominator]["f1"] - f.mean())),
                    avg_hits=float(np.mean([r[denominator + "_hits"] for r in records])),
                    avg_cuts=float(np.mean([r[denominator + "_cuts"] for r in records])),
                )
            entry[policy] = stats
            print(
                lang,
                policy,
                len(records),
                "draws in",
                round(time.perf_counter() - t, 2),
                "s",
                flush=True,
            )
        summary[lang] = entry
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
