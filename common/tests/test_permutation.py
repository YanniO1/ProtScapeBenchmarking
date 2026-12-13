"""Tests of ``features/permutation.py`` (control of the permuted arms, §8)."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import _synthetic  # noqa: E402
from protscape_cagnn.features.bags import Expect, FeatureBuildError, bag_means  # noqa: E402
from protscape_cagnn.features.build import build_feature_set  # noqa: E402
from protscape_cagnn.features.permutation import cyclic_derangement, permute_bags, permute_mean  # noqa: E402


class Permutation(unittest.TestCase):
    def test_bijection_without_fixed_point_single_cycle(self):
        for n in (2, 3, 10, 1000):
            p = cyclic_derangement(n, seed=7)
            self.assertEqual(sorted(p.tolist()), list(range(n)))
            self.assertFalse(np.any(p == np.arange(n)))
            seen, g = 0, 0
            while True:  # un seul cycle de longueur n
                g = int(p[g]); seen += 1
                if g == 0:
                    break
            self.assertEqual(seen, n)

    def test_seed_is_explicit_and_effective(self):
        self.assertTrue(np.array_equal(cyclic_derangement(50, 3), cyclic_derangement(50, 3)))
        self.assertFalse(np.array_equal(cyclic_derangement(50, 3), cyclic_derangement(50, 4)))

    def test_needs_two_genes(self):
        with self.assertRaises(FeatureBuildError):
            cyclic_derangement(1, 0)

    def test_bags_are_moved_whole_and_consistent_with_mean(self):
        emb, names, cids, n_genes = _synthetic.make(0)
        fs = build_feature_set(emb, names, cids, dim=8, expect=Expect(_synthetic.N_CTX, _synthetic.DIM_IN, n_genes))
        perm = cyclic_derangement(len(fs.genes), seed=5)
        inst, off, ctx = permute_bags(fs.instances, fs.offsets, fs.ctx_index, perm)
        self.assertEqual(inst.shape, fs.instances.shape)
        for g in range(len(fs.genes)):
            src = perm[g]
            self.assertTrue(np.array_equal(inst[off[g]:off[g + 1]], fs.instances[fs.offsets[src]:fs.offsets[src + 1]]))
            self.assertTrue(np.array_equal(ctx[off[g]:off[g + 1]], fs.ctx_index[fs.offsets[src]:fs.offsets[src + 1]]))
        # same permutation for the mean and for the bags: the mean of the permuted bags is the permuted mean
        self.assertTrue(np.allclose(bag_means(inst, off), permute_mean(fs.mean, perm), atol=1e-6))
        # the distribution of the values is preserved (that is the whole point of the control)
        self.assertTrue(np.array_equal(np.sort(inst.ravel()), np.sort(fs.instances.ravel())))

    def test_permuted_mean_differs_from_original_at_every_gene(self):
        emb, names, cids, n_genes = _synthetic.make(0)
        fs = build_feature_set(emb, names, cids, dim=8, expect=Expect(_synthetic.N_CTX, _synthetic.DIM_IN, n_genes))
        pm = permute_mean(fs.mean, cyclic_derangement(len(fs.genes), 1))
        self.assertTrue(np.all(np.any(pm != fs.mean, axis=1)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
