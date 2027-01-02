"""Check scoring, evaluation and the consistency of the published results."""

import csv
import json
import shutil
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import diagnose
import fixed_budget as fb
import unseen
import verify


class TestAnalysis(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "turns.txt"

    def test_invalid_budget_summaries(self):
        path = Path(__file__).parent / "results" / "fixed_budget.json"
        for field in ("turns_gaining_hits", "strict_cost_reductions", "exact_words"):
            study = json.loads(path.read_text(encoding="utf-8"))["English"]
            comparison = study["comparisons"]["D_minus_C"]
            if field == "exact_words":
                study["B_summary"][field]["mean"] = -1
            else:
                comparison[field] = comparison["changed_turns"] + 1
            with self.subTest(field=field), self.assertRaises(AssertionError):
                verify.check_budget(study)

    def test_corrupted_shuffle_scores(self):
        # One hit in two cuts against eight true boundaries. Two draws give zero variance.
        scores = dict(gold=8, cuts=2, hits=1, precision=0.5, recall=0.125, f1=0.2)
        stats = dict(mean=0.2, min=0.2, max=0.2, sd=0, effect_pp=0, se_pp=0,
                     avg_hits=1, avg_cuts=2, q95=[0.2, 0.2])
        natural = {"all": scores, "outgoing": scores}
        control = dict(all=stats, outgoing=stats, movable=2, mean_changed=1,
                       changed_share=0.25, changed_of_movable=0.5)
        row = {f"{den}_{key}": value for den in natural for key, value in scores.items()}
        row["changed_turns"] = 1

        def check(**changes):
            with self.path.open("w", newline="", encoding="utf-8") as fp:
                writer = csv.DictWriter(fp, fieldnames=["draw", *row])
                writer.writeheader()
                writer.writerow({"draw": 0, **row})
                writer.writerow({"draw": 1, **row, **changes})
            return verify.check_draws(self.path, natural, control, 2, turns=4)

        self.assertEqual(check(), 2)
        with self.assertRaisesRegex(AssertionError, "mean_changed"):
            check(changed_turns=2)
        for den in natural:
            for metric in ("precision", "recall", "f1"):
                column = f"{den}_{metric}"
                with self.subTest(column=column):
                    with self.assertRaisesRegex(AssertionError, f"draw 1.*{column}"):
                        check(**{column: 0.25})

    def test_same_boundary_hits_different_words(self):
        # The final occurrences change the denominators without adding pairs.
        self.path.write_text("a/b c d/e f g\nb\nb\nb\nc\nc\ne\n", encoding="utf-8")
        result = fb.run(self.path, seed=1, draws=2)
        spaced, free = result["rules"]["C"], result["rules"]["D"]
        self.assertEqual((spaced["hits"], free["hits"]), (2, 2))
        self.assertEqual((spaced["exact_words"], free["exact_words"]), (7, 8))

        length, words, _ = diagnose.analyze(self.path, result)
        self.assertEqual(length["6-8"]["net_if_equal_hits"], 1)
        self.assertEqual(words["mono"]["net"], 1)
        self.assertIsNone(diagnose.add_rates(length["9+"])["recall"])

        self.path.write_text("a/b c\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differs"):
            diagnose.analyze(self.path, result)

    def test_no_changed_cuts_after_json_round_trip(self):
        self.path.write_text("a a\na a\n", encoding="utf-8")
        saved = json.loads(json.dumps(fb.run(self.path, seed=1, draws=2)))
        length, words, _ = diagnose.analyze(self.path, saved)
        self.assertEqual(length["1-3"]["changed"], 0)
        self.assertEqual(words["mono"]["net"], 0)
        self.assertIsNone(diagnose.add_rates(words["multi"])["delta_pp"])

    def test_no_pairs_across_utterances(self):
        scores, scale = fb.fit([("a", "b"), ("c", "a")])
        self.assertNotIn(("b", "c"), scores)
        self.assertEqual(2 * scores["a", "b"], scale)

    def test_parsers_agree_on_bad_rows(self):
        self.path.write_text("a/b c\n\nd/ e\nf g//h\n", encoding="utf-8-sig")
        rows, dropped = fb.read_corpus(self.path)
        held, skipped = unseen.parse(self.path)
        self.assertEqual(rows, [(("a", "b", "c"), (2,))])
        self.assertEqual(dropped, {"blank": 1, "empty_syllable": 2})
        self.assertEqual(skipped, sum(dropped.values()))
        self.assertEqual(held, [(stream, frozenset(gold)) for stream, gold in rows])

    def test_same_stream_with_different_labels_stays_in_one_fold(self):
        self.path.write_text("a/b c\na b/c\na/b c\n", encoding="utf-8")
        result = unseen.run(self.path)
        self.assertEqual(result["ambiguous_sequences"], 1)
        self.assertEqual(sorted(f["test_n"] for f in result["folds"]), [0, 0, 0, 0, 3])
        self.assertTrue(all(f["overlap"] == 0 for f in result["folds"]))
        self.assertIsNone(result["pooled"]["eligible_unseen_pair_in_window_rate"])
        json.dumps(result, allow_nan=False)

    def test_unseen_middle_pair(self):
        # Both flanks occur in training. Only the middle transition is new.
        trained = unseen.fit([(("a", "b"), set()), (("c", "d"), set())])
        counts = unseen.evaluate(trained, [(("a", "b", "c", "d"), {2})])
        result = unseen.summarize(counts)
        self.assertEqual(result["zero"]["hits"], 1)
        self.assertEqual(result["abstain"]["cuts"], 0)
        self.assertEqual(result["novel_dip"]["hits"], 1)


class TestPublishedResults(unittest.TestCase):
    def test_cuts_require_eligible_windows(self):
        path = Path(__file__).parent / "results" / "unseen.json"
        for all_unseen, policy in ((False, "novel_dip"), (True, "abstain")):
            held = json.loads(path.read_text(encoding="utf-8"))["en"]
            # Keep every score and fold total consistent, but remove one kind of window.
            for sample in [held["pooled"]] + [f["test"] for f in held["folds"]]:
                for key in ("eligible", "eligible_gold"):
                    field = key + "_unseen_pair_in_window"
                    sample[field] = sample[key] if all_unseen else 0
                    sample[field + "_rate"] = float(all_unseen)
            with self.subTest(policy=policy), self.assertRaisesRegex(AssertionError, policy):
                verify.check_folds(held)

    def test_fold_needs_room_for_hits_and_false_cuts(self):
        path = Path(__file__).parent / "results" / "unseen.json"
        data = path.read_text(encoding="utf-8")
        first = json.loads(data)["en"]["folds"][0]["test"]
        gold = first["eligible_gold"]
        other = first["eligible"] - gold
        unseen_gold = first["eligible_gold_unseen_pair_in_window"]
        unseen_other = first["eligible_unseen_pair_in_window"] - unseen_gold
        seen, novel = first["abstain"], first["novel_dip"]

        # Leave one too few boundaries or nonboundaries in fold 0, keeping all scores intact.
        cases = [
            ("novel_dip", novel["hits"] - 1, unseen_other),
            ("novel_dip", unseen_gold, novel["false_cuts"] - 1),
            ("abstain", gold - seen["hits"] + 1, unseen_other),
            ("abstain", unseen_gold, other - seen["false_cuts"] + 1),
        ]
        for policy, boundaries, nonboundaries in cases:
            held = json.loads(data)["en"]
            fold = held["folds"][0]["test"]
            for key, value in (("eligible", boundaries + nonboundaries), ("eligible_gold", boundaries)):
                field = key + "_unseen_pair_in_window"
                delta = value - fold[field]
                for sample in (fold, held["pooled"]):
                    sample[field] += delta
                    sample[field + "_rate"] = sample[field] / sample[key]
            with self.subTest(policy=policy, boundaries=boundaries):
                with self.assertRaisesRegex(AssertionError, f"fold 0 {policy}"):
                    verify.check_folds(held)

    def test_corrupted_summaries(self):
        source = Path(__file__).parent / "results"
        # Change one field at a time, keeping all underlying counts intact.
        cases = [
            ("order/summary.json", ("de", "natural", "outgoing", "precision")),
            ("order/summary.json", ("en", "free", "all", "sd")),
            ("unseen.json", ("en", "folds", 2, "test", "abstain", "recall")),
            ("unseen.json", ("de", "pooled", "novel_dip", "precision")),
            ("fixed_budget.json", ("English", "rules", "C", "boundary_f1")),
            ("fixed_budget.json", ("German", "B_summary", "precision", "sd")),
            ("diagnostics/metrics.json", ("word_type", 0, "delta_pp")),
            ("diagnostics/length_standardization.json", ("length_bands", "standardized_gap_pp")),
        ]
        with TemporaryDirectory() as folder:
            trial = shutil.copytree(source, Path(folder) / "results")
            with redirect_stdout(StringIO()):
                verify.verify(trial)
            for filename, keys in cases:
                with self.subTest(filename=filename, keys=keys):
                    path = trial / filename
                    saved = path.read_text(encoding="utf-8")
                    data = json.loads(saved)
                    row = data
                    for key in keys[:-1]:
                        row = row[key]
                    row[keys[-1]] += 0.01
                    path.write_text(json.dumps(data), encoding="utf-8")
                    try:
                        with self.assertRaises(AssertionError):
                            verify.verify(trial)
                    finally:
                        path.write_text(saved, encoding="utf-8")


@unittest.skipUnless(find_spec("numpy"), "Order controls require NumPy")
class TestOrder(unittest.TestCase):
    def test_shuffle_keeps_words_in_their_utterance(self):
        import numpy as np
        from segment import Corpus

        rows = [[("a", "b"), ("c",), ("d", "e")], [("f",), ("g",)]]
        corpus = Corpus(rows)
        for policy in ("matched", "free"):
            rng = np.random.default_rng(2700)
            changed = 0
            for _ in range(20):
                order, n = corpus.shuffle(policy, rng)
                changed += n
                self.assertEqual(set(order[:3]), {0, 1, 2})
                self.assertEqual(set(order[3:]), {3, 4})
                if policy == "matched":
                    self.assertEqual(order[1], 1)
            self.assertGreater(changed, 0)

    def test_no_movable_words(self):
        import numpy as np
        from segment import Corpus

        corpus = Corpus([[("a",), ("a",)]])
        order, n = corpus.shuffle("matched", np.random.default_rng(2700))
        self.assertEqual((corpus.movable["matched"], n), (0, 0))
        result = corpus.run(order, detail=True)["all"]
        self.assertEqual(result["gold"], 1)
        self.assertIsNone(result["precision"])
