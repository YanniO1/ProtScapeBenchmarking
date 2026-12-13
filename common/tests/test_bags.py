"""Tests of ``features/bags.py`` and the checks of ``features/build.py``.

Reference: docs/00-contexte.md §2.1 (irregular bags, minimum size 1, maximum 181,
no gene in all 207 contexts) and §7.5 (offsets/instances format).
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import _synthetic  # noqa: E402
from protscape_cagnn.features.bags import (Expect, FeatureBuildError, bag_means, bag_sizes,  # noqa: E402
                                           build_index, validate_inputs)
from protscape_cagnn.features.build import build_feature_set  # noqa: E402


def _naive_index(names, cell_ids):
    bags = {}
    for ci, cid in enumerate(cell_ids):
        for row, g in enumerate(names[cid]):
            bags.setdefault(g, []).append((ci, row))
    genes = sorted(bags)
    return genes, bags


class Index(unittest.TestCase):
    def test_matches_naive_reference(self):
        emb, names, cids, n_genes = _synthetic.make(1)
        genes, offsets, order, ctx_index = build_index(names, cids)
        ref_genes, ref_bags = _naive_index(names, cids)
        self.assertEqual(genes, ref_genes)
        base = np.concatenate([[0], np.cumsum([len(names[c]) for c in cids])])
        for gi, g in enumerate(genes):
            s, e = offsets[gi], offsets[gi + 1]
            self.assertEqual(e - s, len(ref_bags[g]))
            for k, (ci, row) in enumerate(ref_bags[g]):
                self.assertEqual(int(order[s + k]), int(base[ci] + row))
                self.assertEqual(int(ctx_index[s + k]), ci)

    def test_sizes_one_and_all_contexts(self):
        emb, names, cids, n_genes = _synthetic.make(0)
        genes, offsets, _, _ = build_index(names, cids)
        sizes = dict(zip(genes, bag_sizes(offsets)))
        self.assertEqual(sizes["G_ONE"], 1)                 # sac de taille 1 (§2.1)
        self.assertEqual(sizes["G_ALL"], _synthetic.N_CTX)  # present partout

    def test_bag_of_181_and_offsets_bounds(self):
        n = 181  # taille maximale du §2.1
        cids = [f"C{i}" for i in range(n)]
        names = {c: ["BIG"] for c in cids}
        names["C0"] = ["BIG", "ONE"]
        genes, offsets, order, ctx_index = build_index(names, cids)
        self.assertEqual(genes, ["BIG", "ONE"])
        self.assertEqual(offsets.tolist(), [0, 181, 182])
        self.assertEqual(offsets.dtype, np.int64)
        self.assertEqual(int(offsets[-1]), len(order))
        self.assertEqual(ctx_index[:181].tolist(), list(range(181)))  # context order within the bag

    def test_bag_means_matches_naive(self):
        rng = np.random.default_rng(0)
        offsets = np.array([0, 1, 4, 9], dtype=np.int64)
        x = rng.normal(size=(9, 3)).astype(np.float32)
        got = bag_means(x, offsets)
        for i in range(3):
            self.assertTrue(np.allclose(got[i], x[offsets[i]:offsets[i + 1]].mean(axis=0), atol=1e-6))

    def test_empty_bag_is_refused(self):
        with self.assertRaises(FeatureBuildError):
            bag_means(np.zeros((3, 2), dtype=np.float32), np.array([0, 2, 2, 3], dtype=np.int64))


class Checks(unittest.TestCase):
    """Each requested check makes the construction fail, and a sound case passes."""

    def setUp(self):
        self.emb, self.names, self.cids, self.n_genes = _synthetic.make(0)
        self.expect = Expect(_synthetic.N_CTX, _synthetic.DIM_IN, self.n_genes)

    def _build(self, emb=None, names=None, cids=None, expect=None):
        return build_feature_set(emb or self.emb, names or self.names, cids or self.cids,
                                 dim=8, expect=expect or self.expect)

    def test_healthy_input_passes(self):
        self.assertEqual(len(self._build().genes), self.n_genes)

    def test_wrong_number_of_contexts(self):
        with self.assertRaisesRegex(FeatureBuildError, "contextes"):
            self._build(expect=Expect(_synthetic.N_CTX + 1, _synthetic.DIM_IN, self.n_genes))

    def test_wrong_dimension(self):
        with self.assertRaisesRegex(FeatureBuildError, "dimension"):
            self._build(expect=Expect(_synthetic.N_CTX, _synthetic.DIM_IN + 1, self.n_genes))

    def test_names_and_rows_misaligned(self):
        names = {k: list(v) for k, v in self.names.items()}
        names[self.cids[2]] = names[self.cids[2]][:-1]
        with self.assertRaisesRegex(FeatureBuildError, "len\\(names\\[cid\\]\\)"):
            self._build(names=names)

    def test_duplicate_gene_in_a_context(self):
        names = {k: list(v) for k, v in self.names.items()}
        emb = dict(self.emb)
        cid = self.cids[1]
        names[cid] = names[cid] + [names[cid][0]]
        emb[cid] = np.vstack([emb[cid], emb[cid][:1]])  # rows and names stay aligned: only the duplicate is faulty
        with self.assertRaisesRegex(FeatureBuildError, "deux fois"):
            self._build(emb=emb, names=names)

    def test_wrong_number_of_genes(self):
        with self.assertRaisesRegex(FeatureBuildError, "genes"):
            self._build(expect=Expect(_synthetic.N_CTX, _synthetic.DIM_IN, self.n_genes + 1))

    def test_checks_survive_python_dash_O(self):
        """The checks are not ``assert``: ``python -O`` does not strip them."""
        src = (ROOT / "src" / "protscape_cagnn" / "features" / "bags.py").read_text()
        self.assertNotIn("\n    assert ", src)
        self.assertNotIn("\n        assert ", src)

    def test_default_expectations_are_section_2_1(self):
        e = Expect()
        self.assertEqual((e.n_contexts, e.dim_in, e.n_genes), (207, 1536, 14782))


if __name__ == "__main__":
    unittest.main(verbosity=2)
