"""Tests de ``features/projection.py`` et de la coherence C/D dans ``features/build.py``.

Reference : docs/00-contexte.md §7.1 (projection puis remise a l'echelle Xavier du
type vise) et §7.5 (verification attendue : ecart-type 0,008486, centre).

Tolerance sur l'ecart-type, et pourquoi elle n'est pas « exacte » :

* la cible analytique est ``sqrt(2 / (dim + n_nodes))`` = 0,0084864... ; le contexte
  l'ecrit « 0,008486 » (six decimales), donc on accepte un ecart de 5e-7, la demi-unite
  de la derniere decimale, et pas plus ;
* l'ecart-type mesure sur la moyenne derivee est stocke en float32 : on accepte
  ``rtol = 1e-4``. C'est ~1000 fois l'erreur d'arrondi attendue (~1e-7), donc ce n'est
  pas une marge qui cache une erreur : un vrai defaut de repere (ancien ordre
  echelle-puis-centrage) se chiffre en pourcents, et le test le montre ci-dessous.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import _synthetic  # noqa: E402
from protscape_cagnn.features import projection as pj  # noqa: E402
from protscape_cagnn.features.bags import Expect, bag_means  # noqa: E402
from protscape_cagnn.features.build import STD_RTOL, build_feature_set  # noqa: E402

DIM = 8
N_NODES = 27671


def _build(seed=0, col_offset=3.0, proj_seed=0):
    emb, names, cids, n_genes = _synthetic.make(seed, col_offset)
    fs = build_feature_set(emb, names, cids, dim=DIM, n_nodes=N_NODES, seed=proj_seed,
                           expect=Expect(_synthetic.N_CTX, _synthetic.DIM_IN, n_genes))
    return fs, emb, names, cids


class Projection(unittest.TestCase):
    def test_shape_dtype_and_determinism(self):
        a = pj.make_projection(1536, 100, seed=0)
        self.assertEqual(a.shape, (1536, 100))
        self.assertEqual(a.dtype, np.float32)
        self.assertTrue(np.array_equal(a, pj.make_projection(1536, 100, seed=0)))
        self.assertFalse(np.array_equal(a, pj.make_projection(1536, 100, seed=1)))

    def test_same_construction_as_section_7_1(self):
        rng = np.random.default_rng(0)
        expected = rng.standard_normal((1536, 100)).astype(np.float32)
        expected /= np.sqrt(100)
        self.assertTrue(np.array_equal(pj.make_projection(1536, 100, 0), expected))

    def test_entries_have_variance_one_over_dim_out(self):
        # 153 600 entrees : l'ecart-type relatif de la variance estimee est ~0,36 % ;
        # 2 % est plus de cinq fois cette incertitude.
        a = pj.make_projection(1536, 100, seed=0)
        self.assertAlmostEqual(float(a.var()) * 100, 1.0, delta=0.02)

    def test_xavier_target_std_for_gene_protein(self):
        t = pj.xavier_target_std(27671, 100)
        self.assertAlmostEqual(t, np.sqrt(2 / 27771), places=12)
        self.assertLessEqual(abs(t - 0.008486), 5e-7)  # arrondi a six decimales du contexte (§2.3, §7.5)
        # Les autres types (§2.3) : disease 0,0108 ; drug 0,0158.
        self.assertAlmostEqual(pj.xavier_target_std(17080, 100), 0.0108, places=4)
        self.assertAlmostEqual(pj.xavier_target_std(7957, 100), 0.0158, places=4)


class SameFrameForMeanAndInstances(unittest.TestCase):
    def test_mean_std_equals_target_and_is_centered(self):
        fs, *_ = _build()
        target = pj.xavier_target_std(N_NODES, DIM)
        self.assertAlmostEqual(float(fs.mean.std(dtype=np.float64)), target, delta=STD_RTOL * target)
        self.assertLess(float(np.abs(fs.mean.mean(axis=0, dtype=np.float64)).max()), 1e-6)

    def test_mean_is_derived_from_transformed_instances(self):
        fs, *_ = _build()
        derived = bag_means(fs.instances, fs.offsets)
        self.assertTrue(np.allclose(fs.mean, derived, atol=1e-7, rtol=0))

    def test_mean_equals_transform_of_raw_mean_independent_reference(self):
        """Reference independante, boucles Python : T(moyenne brute) == moyenne derivee."""
        fs, emb, names, cids = _build()
        proj = pj.make_projection(_synthetic.DIM_IN, DIM, seed=0)
        raw = {}
        for cid in cids:
            p = emb[cid] @ proj
            for row, g in enumerate(names[cid]):
                raw.setdefault(g, []).append(p[row])
        raw_mean = np.array([np.mean(raw[g], axis=0) for g in fs.genes])
        t = pj.AffineTransform(shift=fs.shift, scale=fs.scale)
        self.assertTrue(np.allclose(t.apply(raw_mean), fs.mean, atol=1e-5))

    def test_old_pipeline_missed_the_target(self):
        """L'ancien ordre (echelle sur la moyenne brute, puis centrage) rate la cible : c'est le defaut corrige."""
        fs, emb, names, cids = _build(col_offset=3.0)
        proj = pj.make_projection(_synthetic.DIM_IN, DIM, seed=0)
        raw = {}
        for cid in cids:
            p = emb[cid] @ proj
            for row, g in enumerate(names[cid]):
                raw.setdefault(g, []).append(p[row])
        m = np.array([np.mean(raw[g], axis=0) for g in fs.genes])
        target = pj.xavier_target_std(N_NODES, DIM)
        old = m * (target / m.std())
        old = old - old.mean(axis=0, keepdims=True)
        self.assertLess(float(old.std()), 0.99 * target)  # plus d'1 % sous la cible
        # ... alors que la construction actuelle la tient a rtol 1e-4 (test ci-dessus).

    def test_scale_does_not_depend_on_input_units(self):
        emb, names, cids, n_genes = _synthetic.make(0)
        e = Expect(_synthetic.N_CTX, _synthetic.DIM_IN, n_genes)
        a = build_feature_set(emb, names, cids, dim=DIM, expect=e)
        big = {k: v * 1000.0 for k, v in emb.items()}
        b = build_feature_set(big, names, cids, dim=DIM, expect=e)
        self.assertTrue(np.allclose(a.mean, b.mean, atol=1e-4))

    def test_zero_variance_is_refused(self):
        with self.assertRaises(ValueError):
            pj.fit_transform(np.ones((5, 3)), 0.01)


if __name__ == "__main__":
    unittest.main(verbosity=2)
