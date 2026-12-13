"""Tests des bras exploratoires F (« constant ») et G (« ProtScape + hasard »), ``injection/variants.py``.

Ces bras ont ete decides APRES avoir vu les resultats des graines 1 a 3 : ils sont exploratoires.
"""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import dgl  # noqa: E402

from protscape_cagnn.injection.attach import write_static  # noqa: E402
from protscape_cagnn.injection.plan import make_plan  # noqa: E402
from protscape_cagnn.injection.variants import constant_vector, mix_xavier_and_mean  # noqa: E402
from protscape_cagnn.runner.arms import ARMS  # noqa: E402
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[3])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

GENE, OTHER = "gene/protein", "drug"
N, D = 4000, 100
TARGET_STD = float(np.sqrt(2.0 / (D + N)))  # echelle Xavier de ce type


def xavier(n, d, seed):
    g = torch.Generator().manual_seed(seed)
    b = float(np.sqrt(6.0 / (n + d)))
    return (torch.rand(n, d, generator=g) * 2 - 1) * b


def graph(base_gene, base_other):
    G = dgl.heterograph({(GENE, "ppi", GENE): (torch.tensor([0, 1]), torch.tensor([1, 2])),
                         (OTHER, "tgt", GENE): (torch.tensor([0]), torch.tensor([1]))},
                        num_nodes_dict={GENE: base_gene.shape[0], OTHER: base_other.shape[0]})
    G.nodes[GENE].data["inp"] = base_gene.clone()
    G.nodes[OTHER].data["inp"] = base_other.clone()
    return G


class ConstantArmF(unittest.TestCase):
    def setUp(self):
        self.base = xavier(N, D, 1)
        self.other = xavier(50, D, 2)
        self.G = graph(self.base, self.other)

    def inject(self, rescale=True):
        v = constant_vector(self.base, rescale=rescale)
        write_static(self.G, self.base, torch.arange(N), v.expand(N, D).clone())
        return v

    def test_all_gene_protein_vectors_are_identical(self):
        v = self.inject()
        inp = self.G.nodes[GENE].data["inp"]
        self.assertEqual(inp.shape, (N, D))
        self.assertTrue(torch.equal(inp, v.expand(N, D)))
        self.assertEqual(int(inp.unique(dim=0).shape[0]), 1)

    def test_other_node_types_keep_their_xavier(self):
        self.inject()
        self.assertTrue(torch.equal(self.G.nodes[OTHER].data["inp"], self.other))

    def test_vector_is_derived_from_the_mean_of_the_xavier_of_A_then_rescaled(self):
        v = constant_vector(self.base).double()
        raw = constant_vector(self.base, rescale=False).double()
        cos = float((v * raw).sum() / (v.norm() * raw.norm()))
        self.assertGreater(cos, 0.999999)  # meme direction : une simple homothetie de la moyenne
        self.assertAlmostEqual(float(v.pow(2).mean().sqrt()), float(self.base.double().std()), delta=1e-7)

    def test_rescaling_is_needed_the_raw_mean_is_about_170_times_too_small(self):
        raw = constant_vector(self.base, rescale=False).double().pow(2).mean().sqrt()
        ratio = float(self.base.double().std() / raw)
        self.assertGreater(ratio, 0.5 * np.sqrt(N))   # ~ sqrt(N) = 63 pour N = 4000 ; ~166 pour 27 610
        self.assertLess(ratio, 2.0 * np.sqrt(N))

    def test_a_zero_mean_is_refused_instead_of_dividing_by_zero(self):
        with self.assertRaises(ValueError):
            constant_vector(torch.zeros(10, 5))


class MixArmG(unittest.TestCase):
    def setUp(self):
        self.base = xavier(N, D, 1)                       # « Xavier de A »
        self.other = xavier(50, D, 2)
        rows = np.sort(np.random.default_rng(0).choice(N, size=2400, replace=False))
        self.rows = torch.as_tensor(rows)
        # ProtScape factice a l'echelle cible, INDEPENDANT du Xavier (c'est l'hypothese de l'echelle 1/sqrt(2))
        rng = np.random.default_rng(5)
        self.mean = torch.from_numpy(rng.standard_normal((len(rows), D)) * TARGET_STD).float()
        self.G = graph(self.base, self.other)
        self.mixed = mix_xavier_and_mean(self.base[self.rows], self.mean)
        write_static(self.G, self.base, self.rows, self.mixed)

    def test_uncovered_checksum_is_identical_to_arm_A(self):
        unc = torch.ones(N, dtype=torch.bool)
        unc[self.rows] = False
        inp = self.G.nodes[GENE].data["inp"]
        self.assertTrue(torch.equal(inp[unc], self.base[unc]))
        self.assertEqual(float(inp[unc].double().sum()), float(self.base[unc].double().sum()))

    def test_covered_variance_equals_the_target_within_1_percent(self):
        inp = self.G.nodes[GENE].data["inp"][self.rows].double()
        self.assertAlmostEqual(float(inp.var() / TARGET_STD ** 2), 1.0, delta=0.01)

    def test_summing_without_the_factor_would_miss_the_target_by_a_factor_two(self):
        raw = (self.base[self.rows] + self.mean).double()
        self.assertAlmostEqual(float(raw.var() / TARGET_STD ** 2), 2.0, delta=0.04)

    def test_both_components_weigh_the_same(self):
        xs = self.base[self.rows].double()
        c = (self.mixed.double() * xs).sum() / xs.pow(2).sum()           # part de Xavier dans le melange
        d = (self.mixed.double() * self.mean.double()).sum() / self.mean.double().pow(2).sum()
        self.assertAlmostEqual(float(c), 1 / np.sqrt(2), delta=0.02)
        self.assertAlmostEqual(float(d), 1 / np.sqrt(2), delta=0.02)

    def test_other_node_types_untouched(self):
        self.assertTrue(torch.equal(self.G.nodes[OTHER].data["inp"], self.other))

    def test_shape_mismatch_is_refused(self):
        with self.assertRaises(ValueError):
            mix_xavier_and_mean(torch.zeros(3, D), torch.zeros(4, D))


class ArmDefinitions(unittest.TestCase):
    def test_flags(self):
        F, G = ARMS["F"], ARMS["G"]
        self.assertEqual((F.source, F.permuted, F.attention, F.injects, F.needs_features), ("constant", False, False, True, False))
        self.assertEqual((G.source, G.permuted, G.attention, G.injects, G.needs_features), ("mean_plus_xavier", False, False, True, True))
        self.assertFalse(ARMS["A"].needs_features)
        for k in "BCDE":
            self.assertTrue(ARMS[k].needs_features)

    def test_plan_for_F_is_none_and_for_G_is_the_unpermuted_mean(self):
        class Feats:  # le strict necessaire de LoadedFeatures pour la moyenne
            mean = np.arange(12, dtype=np.float32).reshape(4, 3)
        self.assertIsNone(make_plan(ARMS["F"], Feats, np.arange(2), np.arange(2), 0))
        plan = make_plan(ARMS["G"], Feats, np.array([2, 0]), np.array([7, 9]), 0)
        self.assertTrue(np.array_equal(plan.mean, Feats.mean[[2, 0]]))
        self.assertTrue(np.array_equal(plan.node_rows, [7, 9]))


@unittest.skipUnless(Path(f"{_CAGNN_ROOT}/features/mean.npy").exists(), "features reelles absentes")
class RealMeanArmG(unittest.TestCase):
    def test_real_protscape_mean_mixed_with_a_xavier_keeps_the_target_within_1_percent(self):
        F = Path(f"{_CAGNN_ROOT}/features")
        mean = torch.from_numpy(np.load(F / "mean.npy")).float()
        target = json.load(open(F / "transform.json"))["target_std"]
        base = xavier(mean.shape[0], mean.shape[1], 3) * (target / (np.sqrt(6.0 / (mean.shape[0] + mean.shape[1])) / np.sqrt(3)))
        mixed = mix_xavier_and_mean(base, mean).double()
        self.assertAlmostEqual(float(mixed.var() / target ** 2), 1.0, delta=0.01)
        print(f"\n[reel] ecart-type du melange {float(mixed.std()):.6f} | cible {target:.6f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
