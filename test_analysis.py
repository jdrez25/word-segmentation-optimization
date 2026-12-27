"""Small synthetic cases for the study's scoring and evaluation rules."""

import csv
import json
import unittest
from importlib.util import find_spec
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

    def test_corrupted_shuffle_scores(self):
        # One hit in two cuts against eight true boundaries. Two draws give zero variance.
        scores = dict(gold=8, cuts=2, hits=1, precision=0.5, recall=0.125, f1=0.2)
        stats = dict(mean=0.2, effect_pp=0, se_pp=0, q95=[0.2, 0.2])
        natural = {"all": scores, "outgoing": scores}
        control = {"all": stats, "outgoing": stats}
        row = {f"{den}_{key}": value for den in natural for key, value in scores.items()}

        def check(**changes):
            with self.path.open("w", newline="", encoding="utf-8") as fp:
                writer = csv.DictWriter(fp, fieldnames=["draw", *row])
                writer.writeheader()
                writer.writerow({"draw": 0, **row})
                writer.writerow({"draw": 1, **row, **changes})
            return verify.check_draws(self.path, natural, control, 2)

        self.assertEqual(check(), 2)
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
