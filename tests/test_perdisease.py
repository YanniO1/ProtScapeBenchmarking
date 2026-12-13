"""Tests de ``perdisease/`` : les six exigences + metrique ponderee, bootstrap, etiquettes. Donnees synthetiques, CPU."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from protscape_cagnn.perdisease import evalmetrics as EM  # noqa: E402
from protscape_cagnn.perdisease import folds as F  # noqa: E402
from protscape_cagnn.perdisease import inputs as I  # noqa: E402
from protscape_cagnn.perdisease import labels as L  # noqa: E402
from protscape_cagnn.perdisease import train as T  # noqa: E402
from protscape_cagnn.perdisease.model import BagClassifier  # noqa: E402


def toy_bags(n_bags=6, dim=12, seed=0):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 9, size=n_bags)
    offs = np.zeros(n_bags + 1, dtype=np.int64)
    np.cumsum(sizes, out=offs[1:])
    return torch.tensor(rng.normal(size=(int(offs[-1]), dim)), dtype=torch.float32), torch.from_numpy(offs)


class Test1Attention(unittest.TestCase):
    def test_weights_sum_to_one_per_head(self):
        x, o = toy_bags()
        m = BagClassifier(12)
        a = m.attention(x, o)
        for b in range(len(o) - 1):
            s = a[o[b]:o[b + 1]].sum(0)
            self.assertTrue(torch.allclose(s, torch.ones(8), atol=1e-5), s)

    def test_order_invariance(self):
        x, o = toy_bags()
        m = BagClassifier(12)
        ref = m(x, o)
        perm = torch.cat([torch.arange(o[b], o[b + 1]).flip(0) for b in range(len(o) - 1)])   # ordre inverse dans chaque sac
        self.assertTrue(torch.allclose(m(x[perm], o), ref, atol=1e-5))

    def test_efficient_equals_explicit(self):
        x, o = toy_bags()
        for uniform in (False, True):
            m = BagClassifier(12, uniform=uniform)
            self.assertTrue(torch.allclose(m(x, o), m.forward_explicit(x, o), atol=1e-5))

    def test_mean_variant_is_uniform_weights(self):
        x, o = toy_bags()
        m = BagClassifier(12, uniform=True)
        a = m.attention(x, o)
        for b in range(len(o) - 1):
            n = int(o[b + 1] - o[b])
            self.assertTrue(torch.allclose(a[o[b]:o[b + 1]], torch.full((n, 8), 1.0 / n)))


class Test2Folds(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        n = 400
        self.targets = [np.sort(rng.choice(60, size=int(rng.integers(1, 4)), replace=False)) for _ in range(n)]
        self.targets += [t.copy() for t in self.targets[:150]]          # « sels » : meme ensemble de cibles
        self.y = (rng.random(len(self.targets)) < 0.08).astype(int)
        self.groups = F.signatures(self.targets)

    def test_same_targets_same_group(self):
        n = len(self.targets) - 150
        for i in range(150):
            self.assertEqual(self.groups[i], self.groups[n + i])

    def test_no_signature_in_two_folds(self):
        for seed in range(1, 6):
            seen = {}
            for k, (tr, te) in enumerate(F.outer_folds(self.y, self.groups, seed)):
                self.assertFalse(set(self.groups[tr]) & set(self.groups[te]))
                for g in set(self.groups[te]):
                    self.assertNotIn(g, seen)
                    seen[g] = k

    def test_inner_split_grouped_and_inside_train(self):
        tr, te = F.outer_folds(self.y, self.groups, 1)[0]
        fit, val = F.inner_split(tr, self.y, self.groups, 1)
        self.assertFalse(set(fit) & set(val))
        self.assertTrue(set(val) <= set(tr))
        self.assertFalse(set(self.groups[fit]) & set(self.groups[val]))
        self.assertFalse(set(val) & set(te))


class Test3Permuted(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        sizes = rng.integers(1, 7, size=15)
        off = np.zeros(16, dtype=np.int64)
        np.cumsum(sizes, out=off[1:])
        self.store = I.GeneStore(np.arange(100, 115), off, rng.normal(size=(int(off[-1]), 5)).astype(np.float32))
        self.targets = [np.array([100, 103]), np.array([104]), np.array([100, 109, 114]), np.array([110, 111])]

    def test_same_vectors_different_assignment(self):
        real = I.build_variant("real", self.store, self.targets, 3)
        perm = I.build_variant("permuted", self.store, self.targets, 3)
        self.assertEqual([len(t) for t in self.targets], [len(t) for t in self.targets])   # nb de cibles : donnee d'entree
        # meme multiensemble de vecteurs sur TOUS les genes : la table est la meme
        self.assertIs(real.table, perm.table)
        # chaque gene recoit un sac different du sien (derangement)
        pos = {int(g): i for i, g in enumerate(self.store.genes)}
        for g in self.store.genes:
            single = I.build_variant("permuted", self.store, [np.array([g])], 3).bag_rows[0]
            own = I.build_variant("real", self.store, [np.array([g])], 3).bag_rows[0]
            self.assertFalse(np.array_equal(single, own))
        # sacs deplaces en entier : le multiensemble des sacs de genes est conserve
        allperm = I.build_variant("permuted", self.store, [np.array(self.store.genes)], 3).bag_rows[0]
        self.assertEqual(sorted(allperm.tolist()), list(range(self.store.offsets[-1])))

    def test_random_keeps_bag_sizes(self):
        real = I.build_variant("real", self.store, self.targets, 3)
        rnd = I.build_variant("random", self.store, self.targets, 3)
        self.assertEqual([len(b) for b in real.bag_rows], [len(b) for b in rnd.bag_rows])
        b = rnd.table[rnd.bag_rows[0]]                              # un vecteur par gene, repete
        self.assertEqual(len({tuple(r) for r in b}), 2)

    def test_size_shift_reports_change(self):
        real = I.build_variant("real", self.store, self.targets, 3)
        perm = I.build_variant("permuted", self.store, self.targets, 3)
        self.assertEqual(I.size_shift(real, perm)["mean_abs_change"] >= 0, True)

    def test_standardize(self):
        s = I.GeneStore(self.store.genes, self.store.offsets, self.store.instances * 5 + 2).standardize()
        self.assertTrue(np.allclose(s.instances.mean(0), 0, atol=1e-4))
        self.assertTrue(np.allclose(s.instances.std(0), 1, atol=1e-4))


class Test4Lists(unittest.TestCase):
    def test_no_positive_in_negatives_and_variant_independent(self):
        rng = np.random.default_rng(0)
        y = (rng.random(500) < 0.06).astype(int)
        for seed in range(1, 6):
            for k, (tr, te) in enumerate(F.outer_folds(y, np.arange(500), seed)):
                pos, neg = te[y[te] == 1], te[y[te] == 0]
                d1 = EM.balanced_negatives(pos, neg, seed, k, 10, 0)
                d2 = EM.balanced_negatives(pos, neg, seed, k, 10, 0)
                self.assertEqual(len(d1), 10)
                for a, b in zip(d1, d2):
                    self.assertTrue(np.array_equal(a, b))
                    self.assertEqual(len(a), len(pos))
                    self.assertEqual(len(set(a)), len(a))
                    self.assertFalse(set(a) & set(pos))
                    self.assertTrue(set(a) <= set(neg))
                self.assertFalse(all(np.array_equal(d1[0], d) for d in d1[1:]))   # les tirages different

    def test_too_few_negatives_raises(self):
        with self.assertRaises(ValueError):
            EM.balanced_negatives(np.arange(5), np.arange(5, 8), 1, 0, 3, 0)


class Test5Chance(unittest.TestCase):
    def test_random_scores_at_chance(self):
        rng = np.random.default_rng(0)
        n, bal, full, prev = 600, [], [], []
        y = (rng.random(n) < 0.05).astype(int)
        te = np.arange(n)
        pos, neg = te[y == 1], te[y == 0]
        for r in range(150):
            sc = rng.random(n)
            m = EM.fold_metrics(sc, y, te, EM.balanced_negatives(pos, neg, r, 0, 10, 0))
            bal.append(m["bal_auprc"]); full.append(m["full_auprc"]); prev.append(m["prevalence"])
        # 0,5 n'est que la limite : l'attendu exact d'un ordre aleatoire depend de k (plus haut pour k petit)
        self.assertAlmostEqual(float(np.mean(bal)), EM.balanced_chance(int(y.sum())), delta=0.015)
        self.assertGreater(EM.balanced_chance(int(y.sum())), 0.5)
        self.assertAlmostEqual(float(np.mean(full)), float(np.mean(prev)), delta=0.02)

    def test_balanced_chance_values(self):
        self.assertAlmostEqual(EM.balanced_chance(1), 0.75, delta=0.02)          # k=1 : exactement 0,75
        self.assertGreater(EM.balanced_chance(5), EM.balanced_chance(50))        # decroit vers 0,5
        self.assertAlmostEqual(EM.balanced_chance(2000, 40), 0.5, delta=0.02)

    def test_oracle_is_one(self):
        y = np.r_[np.ones(5), np.zeros(95)].astype(int)
        m = EM.fold_metrics(y.astype(float), y, np.arange(100), EM.balanced_negatives(np.arange(5), np.arange(5, 100), 1, 0, 4, 0))
        self.assertAlmostEqual(m["bal_auprc"], 1.0)
        self.assertAlmostEqual(m["full_auroc"], 1.0)


class Test6Gradient(unittest.TestCase):
    def test_gradient_reaches_attention(self):
        x, o = toy_bags()
        m = BagClassifier(12)
        m(x, o).sum().backward()
        for name in ("V", "U", "w"):
            g = getattr(m, name).weight.grad
            self.assertIsNotNone(g)
            self.assertGreater(float(g.abs().sum()), 0.0, name)
        self.assertGreater(float(m.classifier.weight.grad.abs().sum()), 0.0)

    def test_mean_variant_has_no_attention_gradient(self):
        x, o = toy_bags()
        m = BagClassifier(12, uniform=True)
        m(x, o).sum().backward()
        self.assertIsNone(m.V.weight.grad)
        self.assertGreater(float(m.classifier.weight.grad.abs().sum()), 0.0)


class TestMetricsAndBootstrap(unittest.TestCase):
    def test_weighted_ap_matches_sklearn(self):
        from sklearn.metrics import average_precision_score
        rng = np.random.default_rng(0)
        for _ in range(100):
            n = int(rng.integers(4, 30))
            y = rng.integers(0, 2, n)
            if y.sum() == 0:
                continue
            s = rng.integers(0, 5, n).astype(float)             # beaucoup d'egalites
            w = rng.integers(1, 4, n).astype(float)
            self.assertAlmostEqual(EM.weighted_average_precision(s, y, w), average_precision_score(y, s, sample_weight=w), places=10)

    def test_integer_weight_equals_duplication(self):
        s, y = np.array([.9, .6, .4, .2]), np.array([1, 0, 1, 0])
        dup = EM.weighted_average_precision(np.r_[s, s[0]], np.r_[y, 1], np.ones(5))
        self.assertAlmostEqual(EM.weighted_average_precision(s, y, np.array([2, 1, 1, 1.])), dup, places=12)

    def _records(self, better):
        rng = np.random.default_rng(0)
        recs = []
        pos_all = np.arange(30)
        for r in range(25):
            pos = rng.choice(pos_all, 6, replace=False)
            neg = np.arange(100, 106)
            base = rng.random(200)
            good = base.copy(); good[pos] += better
            recs.append({"pos": pos, "neg": neg, "scores": {"a": good, "b": base}})
        return recs

    def test_bootstrap_detects_gain(self):
        r = EM.paired_bootstrap(self._records(2.0), "a", "b", n_boot=200)
        self.assertGreater(r["diff"], 0.2)
        self.assertGreater(r["lo"], 0.0)

    def test_bootstrap_same_variant_is_zero(self):
        r = EM.paired_bootstrap(self._records(0.0), "a", "a", n_boot=100)
        self.assertEqual(r["diff"], 0.0)
        self.assertEqual((r["lo"], r["hi"]), (0.0, 0.0))

    def test_bootstrap_no_gain_interval_contains_zero(self):
        r = EM.paired_bootstrap(self._records(0.0), "a", "b", n_boot=300)
        self.assertLess(r["lo"], 0.0 + 1e-9)
        self.assertGreater(r["hi"], 0.0 - 1e-9)


class TestLabels(unittest.TestCase):
    def setUp(self):
        self.kg = L.KGTables(ind=np.array([[1, 50], [2, 50], [2, 60], [3, 60], [9, 50]]),
                             dt=np.array([[1, 10], [1, 11], [2, 10], [3, 12], [3, 99], [4, 10]]),
                             names={}, other=np.zeros((0, 2), dtype=np.int64))

    def test_candidates_and_dropped(self):
        t = L.build_drug_table(self.kg, covered=[10, 11, 12])
        self.assertEqual(t.drugs.tolist(), [1, 2, 3, 4])
        self.assertEqual(t.n_dropped, 0)
        self.assertEqual([x.tolist() for x in t.targets], [[10, 11], [10], [12], [10]])
        self.assertEqual(t.n_targets_all.tolist(), [2, 1, 2, 1])      # la cible 99 compte dans le KG, pas dans le sac
        t2 = L.build_drug_table(self.kg, covered=[12])
        self.assertEqual((t2.drugs.tolist(), t2.n_dropped), ([3], 3))

    def test_labels_and_other_counts_exclude_target_disease(self):
        t = L.build_drug_table(self.kg, covered=[10, 11, 12])
        y = L.disease_labels(self.kg, t, 50)
        self.assertEqual(y.tolist(), [1, 1, 0, 0])                    # le medicament 9 n'est pas candidat
        self.assertEqual(L.n_ind_other(self.kg, t, 50).tolist(), [0, 1, 1, 0])   # drug 2 : maladie 60 ; drug 3 : 60
        self.assertEqual(L.positives_per_disease(self.kg, t), {50: 2, 60: 2})

    def test_pick_secondary_by_count_only(self):
        self.assertEqual(L.pick_secondary({1: 5, 2: 9, 3: 9, 4: 1}, exclude=2, n=2), [(3, 9), (1, 5)])

    def test_find_disease(self):
        import pandas as pd
        nodes = pd.DataFrame({"node_index": ["7", "8", "9"], "node_type": ["disease"] * 3,
                              "node_id": ["1_5180_3", "15180", "51801"], "node_name": ["PD", "x", "y"]})
        self.assertEqual(L.find_disease(nodes, "0005180"), 7)
        with self.assertRaises(ValueError):
            L.find_disease(nodes, "0000042")


class TestTrainingLearns(unittest.TestCase):
    def test_planted_signal_real_beats_random_vectors(self):
        """Un gene « marqueur » rend positifs les medicaments qui le ciblent ; l'ABMIL sur vecteurs reels l'apprend (CPU, ~secondes)."""
        rng = np.random.default_rng(0)
        G, D = 30, 8
        sizes = rng.integers(2, 6, size=G)
        off = np.zeros(G + 1, dtype=np.int64)
        np.cumsum(sizes, out=off[1:])
        x = rng.normal(size=(int(off[-1]), D)).astype(np.float32)
        marker = {3, 7}
        for g in marker:
            x[off[g]:off[g + 1], 0] += 4.0
        store = I.GeneStore(np.arange(G), off, x).standardize()
        targets = [np.sort(rng.choice(G, size=int(rng.integers(1, 4)), replace=False)) for _ in range(300)]
        y = np.asarray([int(bool(marker & set(t.tolist()))) for t in targets])
        groups = F.signatures(targets)
        (tr, te), = [F.outer_folds(y, groups, 1)[0]]
        fit, val = F.inner_split(tr, y, groups, 1)
        real = I.build_variant("real", store, targets, 1)
        cfg = T.TrainConfig(max_epochs=40, patience=40)
        dev = torch.device("cpu")
        model, tab, info = T.train_one(real, False, y, fit, val, 1, dev, cfg)
        sc = T.predict(model, real, tab, te, dev, 64)
        from sklearn.metrics import roc_auc_score
        self.assertGreater(roc_auc_score(y[te], sc), 0.95, info)

    def test_popularity_uses_other_indications_only(self):
        n_other = np.array([0, 0, 5, 6, 0, 7, 0, 0, 8, 0])
        y = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1, 0])
        s = T.popularity_scores(n_other, np.ones(10), y, np.arange(10))
        self.assertTrue(s[y == 1].min() > s[y == 0].max())


if __name__ == "__main__":
    unittest.main()
