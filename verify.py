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


def check_fields(row, where, **expected):
    for key, value in expected.items():
        actual = row[key]
        assert actual == value and not isinstance(actual, bool), (
            f"{where}, {key}: expected {value}, got {actual!r}"
        )


def ratio(n, d):
    return n / d if d else None


def check_scores(row, where, gold, cuts, f1_key="f1"):
    hits = row["hits"]
    assert 0 <= hits <= min(cuts, gold), where
    check_fields(row, where, precision=ratio(hits, cuts), recall=ratio(hits, gold),
                 **{f1_key: ratio(2 * hits, cuts + gold)})


def check_draw_score(path, row, column, expected):
    # segment.py writes full-precision ratios and leaves undefined scores blank.
    raw = row.get(column)
    where = f"{path}, draw {row['draw']}, {column}"
    try:
        actual = None if raw == "" else float(raw)
    except (TypeError, ValueError) as exc:
        raise AssertionError(f"{where}: invalid score {raw!r}") from exc
    assert actual == expected, f"{where}: expected {expected}, got {raw!r}"


def check_draws(path, natural, control, draws, turns):
    with path.open(newline="", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        fields = {"draw", "changed_turns"}
        for den in ("all", "outgoing"):
            fields.update(f"{den}_{k}" for k in ("gold", "cuts", "hits", "precision", "recall", "f1"))
        assert sorted(reader.fieldnames or []) == sorted(fields), path
        rows = list(reader)
    assert all(None not in row and None not in row.values() for row in rows), path
    assert [int(row["draw"]) for row in rows] == list(range(draws)), path
    moved = [int(row["changed_turns"]) for row in rows]
    movable = control["movable"]
    assert 0 <= min(moved) <= max(moved) <= movable <= turns, path
    mean_changed = statistics.mean(moved)
    check_fields(control, path, mean_changed=mean_changed, changed_share=mean_changed / turns,
                 changed_of_movable=ratio(mean_changed, movable))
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
        check_fields(stats, f"{path} {den}", min=min(values), max=max(values),
                     avg_hits=statistics.mean(int(r[f"{den}_hits"]) for r in rows),
                     avg_cuts=statistics.mean(int(r[f"{den}_cuts"]) for r in rows))
        avg = statistics.mean(values)
        same(avg, stats["mean"])
        same(100 * (natural[den]["f1"] - avg), stats["effect_pp"])
        sd = statistics.stdev(values)
        same(sd, stats["sd"])
        same(100 * sd / math.sqrt(draws), stats["se_pp"])
        quantiles = statistics.quantiles(values, n=40, method="inclusive")
        same(quantiles[0], stats["q95"][0])
        same(quantiles[-1], stats["q95"][1])
    return len(rows)


def check_cut_windows(sample, name):
    # Abstention cuts require three familiar pairs. Only an unseen middle pair
    # can create an extra cut when unseen pairs get probability zero.
    unseen = sample["eligible_unseen_pair_in_window"]
    unseen_gold = sample["eligible_gold_unseen_pair_in_window"]
    seen = sample["eligible"] - unseen
    seen_gold = sample["eligible_gold"] - unseen_gold
    for policy, windows, gold in (("abstain", seen, seen_gold), ("novel_dip", unseen, unseen_gold)):
        score = sample[policy]
        where = f"{name} {policy}"
        assert score["hits"] <= gold, f"{where}: more hits than eligible boundaries"
        assert score["false_cuts"] <= windows - gold, f"{where}: too few positions for false cuts"


def check_folds(held):
    folds = held["folds"]
    pooled = held["pooled"]
    reference = held["reference"]
    assert [f["fold"] for f in folds] == list(range(5))
    assert sum(f["test_types"] for f in folds) == held["unique_sequences"]
    for fold in folds:
        assert fold["overlap"] == 0 and fold["test_n"] == fold["test"]["utterances"]
        assert fold["train_n"] + fold["test_n"] == pooled["utterances"]
        assert fold["train_types"] + fold["test_types"] == held["unique_sequences"]

    rates = {
        "novel_syllables": "syllables", "novel_pairs": "pairs", "novel_prefixes": "pairs",
        "utterances_with_novel_pair": "utterances", "eligible_unseen_pair_in_window": "eligible",
        "eligible_gold_unseen_pair_in_window": "eligible_gold",
    }
    for key in ("gold", "syllables", "pairs", "eligible", "eligible_gold", "utterances", *rates):
        assert sum(f["test"][key] for f in folds) == pooled[key], key
        assert reference[key] == (0 if key in rates else pooled[key]), key
    for policy in ("zero", "abstain", "novel_dip"):
        for key in ("hits", "cuts"):
            assert sum(f["test"][policy][key] for f in folds) == pooled[policy][key], (policy, key)

    samples = {"reference": reference, "pooled": pooled}
    samples.update({f"fold {f['fold']}": f["test"] for f in folds})
    for name, sample in samples.items():
        for field, denom in rates.items():
            assert 0 <= sample[field] <= sample[denom], (name, field)
            check_fields(sample, name, **{field + "_rate": ratio(sample[field], sample[denom])})
        for policy in ("zero", "abstain", "novel_dip"):
            score = sample[policy]
            where = f"{name} {policy}"
            hits, cuts = score["hits"], score["cuts"]
            assert 0 <= hits <= min(cuts, sample["gold"]), where
            check_fields(score, where, false_cuts=cuts - hits)
            if policy == "novel_dip":
                check_fields(score, where, precision=ratio(hits, cuts))
            else:
                check_scores(score, where, sample["gold"], cuts)
                check_fields(score, where, missed=sample["gold"] - hits)
        for key in ("hits", "cuts"):
            assert sample["zero"][key] == sample["abstain"][key] + sample["novel_dip"][key]
        check_cut_windows(sample, name)


def check_natural(controls):
    for den in ("all", "outgoing"):
        row = controls["natural"][den]
        gold, hits = row["gold"], row["hits"]
        eligible, capacity = row["eligible"], row["capacity"]
        assert hits <= capacity <= eligible <= gold
        assert 0 <= row["tied_misses"] <= eligible - hits
        check_scores(row, den, gold, row["cuts"])
        check_fields(row, den, gold=controls["words"] - controls["turns"],
                     gap_count=controls["syllables"] - controls["turns"],
                     edge_misses=gold - eligible, adjacency_loss=eligible - capacity,
                     residual=capacity - hits, other_eligible_misses=eligible - hits - row["tied_misses"],
                     structural_miss_fraction=ratio(gold - capacity, gold - hits),
                     recall_bound=ratio(capacity, gold), f1_bound=ratio(2 * capacity, capacity + gold),
                     all_split_f1=ratio(2 * gold, gold + row["gap_count"]))
        assert row["all_split_words"]["exact"] == controls["mono_words"]
        for field in ("word_scores", "all_split_words"):
            assert 0 <= row[field]["mean_precision"] <= 1
            assert 0 <= row[field]["mean_recall"] <= 1
    for field in ("gold", "eligible", "capacity", "all_split_words"):
        assert controls["natural"]["all"][field] == controls["natural"]["outgoing"][field], field


def check_budget(study):
    assert study["B_draws"] == 99
    rules = study["rules"]
    gold, cuts = rules["A"]["true_boundaries"], rules["A"]["predictions"]
    budget = {int(k): n for k, n in study["budget_histogram"].items()}
    assert sum(budget.values()) == study["turns"]
    assert sum(k * n for k, n in budget.items()) == cuts
    assert sum(n for k, n in budget.items() if k >= 2) == study["turns_k_ge_2"]
    for method in ("A", "C", "D"):
        score = rules[method]
        check_scores(score, method, gold, cuts, "boundary_f1")
        for field in ("macro_boundary_recall", "macro_word_precision", "macro_word_recall"):
            assert 0 <= score[field] <= 1, (method, field)
        check_fields(score, method, turns=study["turns"], true_boundaries=gold, predictions=cuts,
                     false_cuts=cuts - score["hits"], missed=gold - score["hits"])
    for new, old in (("C", "A"), ("D", "C")):
        label = f"{new}_minus_{old}"
        diff = study["comparisons"][label]
        changed = diff["changed_turns"]
        gains, losses = diff["turns_gaining_hits"], diff["turns_losing_hits"]
        reductions = diff["strict_cost_reductions"]
        assert all(type(n) is int and 0 <= n <= changed
                   for n in (changed, gains, losses, reductions)), label
        assert gains + losses <= changed <= study["turns"], label
        if new == "D":
            assert changed <= study["turns_k_ge_2"], label
        hits = rules[new]["hits"] - rules[old]["hits"]
        words = rules[new]["exact_words"] - rules[old]["exact_words"]
        check_fields(diff, label, hit_delta=hits, exact_word_delta=words,
                     boundary_f1_delta_pp=100 * (2 * hits / (gold + cuts)))
        assert diff["one_syllable_word_delta"] + diff["longer_word_delta"] == words
        change = rules[new]["selected_probability_sum"] - rules[old]["selected_probability_sum"]
        same(diff["cost_delta"], change)

    # Rule B uses the same budget on every draw, so each rate scales linearly with hits.
    summary = study["B_summary"]
    # A segmentation with k cuts predicts k + 1 words per turn.
    assert 0 <= summary["exact_words"]["mean"] <= study["turns"] + min(cuts, gold)
    assert 0 <= summary["hits"]["mean"] <= min(cuts, gold)
    for field in ("macro_boundary_recall", "macro_word_precision", "macro_word_recall"):
        assert 0 <= summary[field]["mean"] <= 1, field
    for key, values in summary.items():
        assert math.isfinite(values["sd"]) and values["sd"] >= 0, key
    for key in ("true_boundaries", "predictions", "turns"):
        check_fields(summary[key], key, mean=rules["A"][key], sd=0)
    for stat in ("mean", "sd"):
        hits = summary["hits"][stat]
        same(summary["precision"][stat], hits / cuts)
        same(summary["recall"][stat], hits / gold)
        same(summary["boundary_f1"][stat], 2 * hits / (gold + cuts))
        for key, total in (("false_cuts", cuts), ("missed", gold)):
            same(summary[key][stat], total - hits if stat == "mean" else hits)


def check_table(path, records, groups, rates):
    """Cross-check both formats and reconcile every count across groups and languages."""
    with path.open(newline="", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        assert sorted(reader.fieldnames or []) == sorted(records[0]), path
        rows = list(reader)
    languages = ("English", "German", "Combined")
    ids = {(lang, group) for lang in languages for group in (*groups, "All")}
    table = {(r["language"], r["group"]): r for r in records}
    assert set(table) == ids and len(records) == len(ids), path
    assert {(r["language"], r["group"]) for r in rows} == ids and len(rows) == len(ids), path
    count_fields = set(records[0]) - {"language", "group", *rates}
    for row in rows:
        lang, group = row["language"], row["group"]
        saved = table[lang, group]
        where = f"{path.name} {lang} {group}"
        assert set(row) == set(saved) == set(records[0]), where
        for key in count_fields:
            assert type(saved[key]) is int and int(row[key]) == saved[key], (where, key)
            if group == "All":
                assert saved[key] == sum(table[lang, g][key] for g in groups), (where, key)
            if lang == "Combined":
                pooled = table["English", group][key] + table["German", group][key]
                assert saved[key] == pooled, (where, key)
        for key in rates:
            value = None if row[key] == "" else float(row[key])
            check_fields(saved, where, **{key: value})
    return table


def check_diagnostics(base, metrics):
    length = check_table(base / "length.csv", metrics["length"], ("1-3", "4-5", "6-8", "9+"),
                         ("precision", "recall", "f1"))
    words = check_table(base / "word_type.csv", metrics["word_type"], ("mono", "multi"),
                        ("C_rec", "D_rec", "delta_pp"))
    for key, r in length.items():
        check_scores(r, key, r["gold"], r["cuts"])
        check_fields(r, key, misses=r["gold"] - r["hits"],
                     changed=r["improved"] + r["worse"] + r["same_exact_count"])
        assert r["net"] == r["word_D"] - r["word_C"] == r["gains"] - r["losses"], key
        assert r["hits_D"] - r["hits_C"] == r["gain_boundary"] - r["loss_boundary"], key
    for key, r in words.items():
        n = r["tokens"]
        check_fields(r, key, C_rec=ratio(r["exact_C"], n), D_rec=ratio(r["exact_D"], n),
                     delta_pp=ratio(100 * r["net"], n), net=r["gains"] - r["losses"],
                     exact_C=r["shared"] + r["losses"], exact_D=r["shared"] + r["gains"])
        assert n == r["shared"] + r["gains"] + r["losses"] + r["neither"], key
    for lang in ("English", "German", "Combined"):
        total = length[lang, "All"]
        check_fields(words[lang, "All"], lang, tokens=total["gold"] + total["turns"],
                     exact_C=total["word_C"], exact_D=total["word_D"],
                     gains=total["gains"], losses=total["losses"])
    return length, words


def check_standardization(saved, length):
    languages = ("English", "German")
    common = sorted(g for lang, g in length if lang == "English" and g != "All"
                    and all(length[code, g]["gold"] for code in languages))
    assert saved["length_bands"]["common"] == common
    for label in ("length_bands", "exact_length"):
        entry = saved[label]
        en, de = (entry["results"][lang] for lang in languages)
        assert entry["total_gold"] == en["gold"] + de["gold"]
        for lang in languages:
            score = entry["results"][lang]
            total = length[lang, "All"]
            assert 0 <= score["standardized"] <= 1
            assert score["gold"] + score["excluded"] == total["gold"]
            if not score["excluded"]:
                same(score["original_on_common"], total["recall"])
            # Only the length bands have per-group counts in the published tables.
            if label == "length_bands":
                assert score["gold"] == sum(length[lang, g]["gold"] for g in common)
                weighted = sum(length["Combined", g]["gold"] * length[lang, g]["recall"]
                               for g in common)
                same(score["standardized"], weighted / entry["total_gold"])
        same(entry["original_gap_pp"], 100 * (de["original_on_common"] - en["original_on_common"]))
        same(entry["standardized_gap_pp"], 100 * (de["standardized"] - en["standardized"]))


def verify(base):
    def read(name):
        return json.loads((base / name).read_text(encoding="utf-8"))

    fixed = read("fixed_budget.json")
    order = read("order/summary.json")
    unseen = read("unseen.json")
    length, words = check_diagnostics(base / "diagnostics", read("diagnostics/metrics.json"))
    check_standardization(read("diagnostics/length_standardization.json"), length)

    assert fixed["enumeration_cases"] == 15172 and order["draws"] == 999
    assert order["seed"] == 2700 and order["quantiles"] == "linear"
    assert fixed["English"]["B_seed_first"] == 270000
    assert fixed["German"]["B_seed_first"] == 270000 + fixed["English"]["B_draws"]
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
        same(a["macro_boundary_recall"], natural["mean_recall"])
        check_natural(controls)
        check_budget(study)
        assert sum(study["rejected"].values()) == controls["rejected"] == held["rejected"]
        assert held["reference"]["eligible_gold"] == natural["eligible"]
        for policy in ("free", "matched"):
            checked += check_draws(
                base / "order" / f"{code}_{policy}.csv",
                controls["natural"],
                controls[policy],
                order["draws"],
                controls["turns"],
            )
        check_folds(held)

        row = length[language, "All"]
        check_fields(row, language, turns=study["turns"], cuts=a["predictions"], hits=a["hits"],
                     gold=a["true_boundaries"], word_A=a["exact_words"], eligible=natural["eligible"],
                     turns_at_least_two=study["turns_k_ge_2"])
        assert row["changed"] == study["comparisons"]["D_minus_C"]["changed_turns"]
        assert controls["turns"] == study["turns"] == held["pooled"]["utterances"]
        assert controls["mono_words"] == words[language, "mono"]["tokens"]
        assert controls["syllables"] == held["pooled"]["syllables"]
        for method in ("C", "D"):
            score = study["rules"][method]
            assert score["predictions"] == a["predictions"] == row["cuts"]
            assert score["hits"] == row["hits_" + method]
            assert score["exact_words"] == row["word_" + method]
        changes = study["comparisons"]["D_minus_C"]
        for group, key in [("mono", "one_syllable_word_delta"), ("multi", "longer_word_delta")]:
            detail = words[language, group]
            assert changes[key] == detail["net"] == detail["exact_D"] - detail["exact_C"]

    total = length["Combined", "All"]
    assert (
        total["hits_D"] - total["hits_C"]
        == total["gain_boundary"] - total["loss_boundary"]
        == 9
    )
    assert (
        total["word_D"] - total["word_C"]
        == total["gains"] - total["losses"]
        == 951
    )
    for group, expected in (("mono", 1563), ("multi", -612)):
        assert sum(words[lang, group]["net"] for lang in ("English", "German")) == expected
        assert words["Combined", group]["net"] == expected
    assert total["turns_with_equal_hits"] == 1325 and total["net_if_equal_hits"] == 862
    assert total["turns"] == 37731 and total["cuts"] == 27484
    print(f"{checked:,} shuffle draws and 10 held-out folds checked.")
    print(f"{total['turns']:,} utterances, {total['cuts']:,} cuts per method")
    for label, key in [("Correct boundaries", "hits"), ("Exact words", "word")]:
        before, after = (total[key + "_" + method] for method in ("C", "D"))
        print(f"{label:<19} {before:,} -> {after:,} ({after - before:+,})")
    print(
        f"Net word gain where boundary hits stayed constant: {total['net_if_equal_hits']:+,}"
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
