"""Tests de ``eval/paper_metric.py`` : cas jouets calcules a la main, et sanity du classement aleatoire."""

import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from protscape_cagnn.eval.paper_metric import (average_precision, build_lists, k_stats, list_metrics,  # noqa: E402
                                               pair_key, random_ranking_metrics, random_rows, rows_from_scores,
                                               sample_negatives, summarize, unique_pairs)


class HandComputed(unittest.TestCase):
    def test_two_positives_alternating(self):
        # scores 0.9(+) 0.8(-) 0.3(+) 0.2(-) : P@1=1, P@3=2/3 -> AP = (1 + 2/3)/2 = 5/6
        m = list_metrics([0.9, 0.8, 0.3, 0.2], [1, 0, 1, 0])
        self.assertAlmostEqual(m["auprc"], 5 / 6, places=12)
        self.assertAlmostEqual(m["ap5"], 5 / 6, places=12)      # K plafonne a 4 ; / min(5, 2)
        self.assertAlmostEqual(m["ap10"], 5 / 6, places=12)
        self.assertAlmostEqual(m["recall5"], 1.0)               # top 4 contient les 2 positifs
        self.assertAlmostEqual(m["mrr10"], 1.0)

    def test_k_equal_one_positive_first_and_last(self):
        first = list_metrics([0.9, 0.1], [1, 0])
        last = list_metrics([0.1, 0.9], [1, 0])
        self.assertEqual((first["auprc"], first["mrr10"], first["ap5"]), (1.0, 1.0, 1.0))
        self.assertEqual((last["auprc"], last["mrr10"], last["ap5"]), (0.5, 0.5, 0.5))

    def test_recall_at_5_with_a_long_list(self):
        # k = 3, liste de 6 ; positifs aux rangs 1, 5, 6 : recall@5 = 2/3 ; AP@5 = (1/1 + 2/5) / min(5,3)=3 ; MRR = 1
        labels = [1, 0, 0, 0, 1, 1]
        scores = [6, 5, 4, 3, 2, 1]
        m = list_metrics(scores, labels)
        self.assertAlmostEqual(m["recall5"], 2 / 3)
        self.assertAlmostEqual(m["ap5"], (1 + 2 / 5) / 3)
        self.assertAlmostEqual(m["recall10"], 1.0)
        self.assertAlmostEqual(m["auprc"], (1 + 2 / 5 + 3 / 6) / 3)

    def test_mrr_is_zero_when_the_first_positive_is_beyond_rank_10(self):
        labels = [0] * 11 + [1]
        m = list_metrics(np.arange(12, 0, -1), labels)
        self.assertEqual(m["mrr10"], 0.0)

    def test_matches_scikit_learn(self):
        from sklearn.metrics import average_precision_score
        rng = np.random.default_rng(0)
        for _ in range(200):
            n = int(rng.integers(2, 30))
            y = rng.integers(0, 2, n)
            if y.sum() == 0:
                continue
            s = np.round(rng.random(n), 1)                      # arrondi : beaucoup d'egalites
            self.assertAlmostEqual(average_precision(s, y), average_precision_score(y, s), places=12)

    def test_ties_between_positive_and_negative_are_flagged(self):
        self.assertEqual(list_metrics([0.5, 0.5], [1, 0])["tie_pos_neg"], 1.0)
        self.assertEqual(list_metrics([0.6, 0.5], [1, 0])["tie_pos_neg"], 0.0)


class RandomRanking(unittest.TestCase):
    def test_k_equal_one_random_ranking_averages_075_exactly_by_enumeration(self):
        vals = [list_metrics(list(p), [1, 0])["auprc"] for p in itertools.permutations([0.1, 0.9])]
        self.assertEqual(sum(vals) / len(vals), 0.75)

    def test_k_equal_one_random_ranking_monte_carlo(self):
        m = random_ranking_metrics([1, 0], np.random.default_rng(1), n_perm=4000)
        self.assertAlmostEqual(m["auprc"], 0.75, delta=0.02)
        self.assertAlmostEqual(m["mrr10"], 0.75, delta=0.02)    # (1 + 1/2)/2
        self.assertAlmostEqual(m["recall5"], 1.0)

    def test_lists_of_a_random_model_with_k_one_average_075(self):
        rng = np.random.default_rng(3)
        vals = [list_metrics(rng.random(2), [1, 0], rng)["auprc"] for _ in range(20000)]
        self.assertAlmostEqual(float(np.mean(vals)), 0.75, delta=0.01)


class Negatives(unittest.TestCase):
    def setUp(self):
        self.pool = np.arange(100)
        self.known = {7: {1, 2, 3, 50}, 8: {9}}
        self.test = {7: [10, 11], 8: [12], 9: [13, 14, 15]}

    def test_negatives_exclude_every_known_indication_and_the_test_positives(self):
        lists = build_lists(self.test, self.known, self.pool, n_draws=5, seed=0)
        for (d, dis), (pos, neg) in lists.items():
            self.assertEqual(len(neg), len(pos))
            self.assertFalse(set(neg) & (self.known.get(dis, set()) | set(pos.tolist())))
            self.assertEqual(len(set(neg)), len(neg))

    def test_same_negatives_regardless_of_order_and_of_other_diseases(self):
        a = build_lists(self.test, self.known, self.pool, 3, seed=4)
        b = build_lists({9: self.test[9], 7: self.test[7]}, self.known, self.pool, 3, seed=4)
        for key in b:
            self.assertTrue(np.array_equal(a[key][1], b[key][1]))

    def test_draws_differ_and_seed_changes_them(self):
        a = build_lists(self.test, self.known, self.pool, 2, seed=0)
        self.assertFalse(np.array_equal(a[(0, 9)][1], a[(1, 9)][1]))
        c = build_lists(self.test, self.known, self.pool, 2, seed=1)
        self.assertFalse(np.array_equal(a[(0, 9)][1], c[(0, 9)][1]))

    def test_also_exclude(self):
        lists = build_lists({7: [10]}, self.known, self.pool, 1, 0, also_exclude={7: set(range(11, 99))})
        # reservoir = 0..99 sans les connus {1,2,3,50}, sans le positif {10}, sans les exclus 11..98 -> {0, 4..9, 99}
        self.assertTrue(set(lists[(0, 7)][1]) <= ({0, 99} | set(range(4, 10))))

    def test_sample_negatives_never_exceeds_the_candidates(self):
        self.assertEqual(len(sample_negatives(1, 5, 0, 0, np.array([3, 4]))), 2)


class FromScoresToRows(unittest.TestCase):
    def setUp(self):
        self.test = {7: [10, 11], 8: [12], 9: [13, 14, 15]}
        self.known = {7: {1, 2}, 8: {9}}
        self.lists = build_lists(self.test, self.known, np.arange(200), n_draws=4, seed=0)
        self.keys = unique_pairs(self.lists)

    def test_every_pair_is_scored_exactly_once_and_keys_are_sorted(self):
        self.assertTrue(np.all(np.diff(self.keys) > 0))
        n_expected = len(set(
            [int(pair_key(p, d)) for (_, d), (pos, neg) in self.lists.items() for p in pos]
            + [int(pair_key(p, d)) for (_, d), (pos, neg) in self.lists.items() for p in neg]))
        self.assertEqual(len(self.keys), n_expected)

    def test_an_oracle_scores_one_and_the_reverse_oracle_is_below_chance(self):
        pos_keys = {int(pair_key(p, d)) for (_, d), (pos, _) in self.lists.items() for p in pos}
        oracle = np.array([1.0 if int(k) in pos_keys else 0.0 for k in self.keys]) + np.linspace(0, 1e-3, len(self.keys))
        rows = rows_from_scores(self.lists, self.keys, oracle, "ORACLE", 1, "fwd")
        self.assertTrue(all(r["auprc"] == 1.0 and r["mrr10"] == 1.0 for r in rows))
        self.assertEqual(len(rows), 4 * 3)
        worst = rows_from_scores(self.lists, self.keys, -oracle, "WORST", 1, "fwd")
        self.assertTrue(all(r["auprc"] < 1.0 for r in worst))

    def test_ties_everywhere_give_the_all_tied_value_not_a_lucky_order(self):
        rows = rows_from_scores(self.lists, self.keys, np.zeros(len(self.keys)), "CONST", 1, "fwd")
        # toutes egalites : un seul seuil, precision = k/2k = 0.5 pour tout k
        self.assertTrue(all(abs(r["auprc"] - 0.5) < 1e-12 for r in rows))
        self.assertTrue(all(r["tie_pos_neg"] == 1.0 for r in rows))

    def test_random_scores_and_the_random_baseline_agree_with_each_other(self):
        rng = np.random.default_rng(5)
        big = build_lists({d: list(range(3)) for d in range(300)}, {}, np.arange(500), 5, seed=1)
        keys = unique_pairs(big)
        m = summarize(rows_from_scores(big, keys, rng.random(len(keys)), "R", 1, "fwd"), keys=("auprc",))["auprc"]
        b = summarize(random_rows(big, n_perm=20), keys=("auprc",))["auprc"]
        self.assertAlmostEqual(m, b, delta=0.02)

    def test_missing_pair_is_an_error(self):
        with self.assertRaises(KeyError):
            rows_from_scores(self.lists, self.keys[:-3], np.zeros(len(self.keys) - 3), "X", 1, "fwd")

    def test_k_equal_one_random_model_averages_075_over_many_diseases(self):
        lists = build_lists({d: [d % 50] for d in range(2000)}, {}, np.arange(300), 3, seed=2)
        keys = unique_pairs(lists)
        rows = rows_from_scores(lists, keys, np.random.default_rng(0).random(len(keys)), "R", 1, "fwd")
        self.assertAlmostEqual(float(np.mean([r["auprc"] for r in rows])), 0.75, delta=0.015)
        self.assertEqual({r["k"] for r in rows}, {1})


class Summary(unittest.TestCase):
    def test_mean_over_diseases_then_draws(self):
        rows = [{"draw": 0, "auprc": 1.0}, {"draw": 0, "auprc": 0.5}, {"draw": 1, "auprc": 0.5}]
        s = summarize(rows, keys=("auprc",))
        self.assertAlmostEqual(s["auprc"], np.mean([0.75, 0.5]))

    def test_k_stats(self):
        n, mu, sd = k_stats([1, 2, 3, 6])
        self.assertEqual((n, mu), (4, 3.0))
        self.assertAlmostEqual(sd, np.std([1, 2, 3, 6], ddof=1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
