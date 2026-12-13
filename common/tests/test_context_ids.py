"""Identifiants de contexte ENTIERS (``cell_ids`` de ``protein_embeddings.pt``) dans ``features/``.

Contexte : le premier lancement reel de ``features.sbatch`` a pris les 207 contextes, passe tous les
controles et les post-conditions, puis plante a l'ecriture : ``ctx_names`` contenait des entiers
(``TypeError: sequence item 0: expected str instance, int found``) et le dossier de sortie est reste a
moitie ecrit. Ces tests figent la correction : conversion en texte a UN seul endroit, coherente avec
``ctx_index`` (indice de position, independant du type) et avec les lectures en aval.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import _synthetic  # noqa: E402
from protscape_cagnn.features.bags import Expect, FeatureBuildError  # noqa: E402
from protscape_cagnn.features.build import build_feature_set  # noqa: E402
from protscape_cagnn.features.io import load_feature_dir  # noqa: E402


def _build(int_ids, **kw):
    emb, names, cids, n_genes = _synthetic.make(0, int_ids=int_ids)
    expect = Expect(_synthetic.N_CTX, _synthetic.DIM_IN, n_genes)
    return build_feature_set(emb, names, cids, dim=8, expect=expect, **kw), (emb, names, cids, expect)


class IntegerContextIds(unittest.TestCase):
    def test_synthetic_ids_really_are_integers(self):
        _, (_, _, cids, _) = _build(True)
        self.assertTrue(all(isinstance(c, int) for c in cids))

    def test_ctx_names_are_text_even_for_integer_ids(self):
        fs, (_, _, cids, _) = _build(True)
        self.assertTrue(all(isinstance(c, str) for c in fs.ctx_names))
        self.assertEqual(fs.ctx_names, [str(c) for c in cids])

    def test_save_with_integer_ids_regression(self):
        """Le cas exact du plantage : save() ne doit plus lever, et tout doit se relire."""
        fs, (_, _, cids, _) = _build(True)
        with tempfile.TemporaryDirectory() as d:
            fs.save(d)
            self.assertEqual((Path(d) / "ctx_names.txt").read_text().split(), [str(c) for c in cids])
            meta = json.loads((Path(d) / "transform.json").read_text())
            self.assertEqual(meta["n_genes"], len(fs.genes))
            self.assertIsInstance(meta["scale"], float)
            back = load_feature_dir(d)
            self.assertEqual(back.ctx_names, [str(c) for c in cids])
            self.assertTrue(np.array_equal(back.ctx_index, fs.ctx_index))
            self.assertLess(int(back.ctx_index.max()), len(back.ctx_names))
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()),
                             sorted(["genes.txt", "ctx_names.txt", "offsets.npy", "instances.npy", "ctx_index.npy",
                                     "mean.npy", "proj.npy", "shift.npy", "transform.json"]))

    def test_integer_and_text_ids_give_identical_features(self):
        """Meme ordre de contextes => memes features, meme ctx_index : la conversion est coherente."""
        a, _ = _build(True)
        b, _ = _build(False)
        for name in ("offsets", "instances", "ctx_index", "mean", "shift"):
            self.assertTrue(np.array_equal(getattr(a, name), getattr(b, name)), name)
        self.assertEqual(a.genes, b.genes)
        self.assertEqual(a.scale, b.scale)

    def test_ctx_index_is_a_position_in_cell_ids_not_a_name(self):
        fs, (_, names, cids, _) = _build(True)
        g = fs.genes.index("G_ALL")  # present dans tous les contextes
        s, e = fs.offsets[g], fs.offsets[g + 1]
        self.assertEqual(fs.ctx_index[s:e].tolist(), list(range(len(cids))))  # positions 0..4, pas 140, 64, ...

    def test_save_converts_every_name_to_text(self):
        """save() convertit en texte meme un FeatureSet construit a la main avec des types quelconques."""
        fs, _ = _build(True)
        fs.ctx_names = [140, 64.0, None, "x", 5]
        fs.genes = [1.5, None] + fs.genes[2:]
        with tempfile.TemporaryDirectory() as d:
            fs.save(d)
            self.assertEqual((Path(d) / "ctx_names.txt").read_text().split(), ["140", "64.0", "None", "x", "5"])

    def test_save_prepares_text_before_creating_any_file(self):
        fs, _ = _build(True)
        fs.scale = "pas un nombre"                       # float() leve avant toute ecriture
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "features"
            with self.assertRaises(ValueError):
                fs.save(str(out))
            self.assertFalse(out.exists())               # aucun dossier a moitie ecrit


class KeyResolution(unittest.TestCase):
    def test_names_keyed_by_text_while_embeddings_keyed_by_int(self):
        emb, names, cids, n_genes = _synthetic.make(0, int_ids=True)
        names_txt = {str(k): v for k, v in names.items()}
        expect = Expect(_synthetic.N_CTX, _synthetic.DIM_IN, n_genes)
        a = build_feature_set(emb, names, cids, dim=8, expect=expect)
        b = build_feature_set(emb, names_txt, cids, dim=8, expect=expect)
        self.assertTrue(np.array_equal(a.instances, b.instances))

    def test_text_cell_ids_with_integer_keys(self):
        emb, names, cids, n_genes = _synthetic.make(0, int_ids=True)
        expect = Expect(_synthetic.N_CTX, _synthetic.DIM_IN, n_genes)
        a = build_feature_set(emb, names, cids, dim=8, expect=expect)
        b = build_feature_set(emb, names, [str(c) for c in cids], dim=8, expect=expect)
        self.assertTrue(np.array_equal(a.instances, b.instances))

    def test_missing_key_names_the_forms_tried(self):
        emb, names, cids, n_genes = _synthetic.make(0, int_ids=True)
        del names[cids[1]]
        with self.assertRaisesRegex(FeatureBuildError, r"absent de protein_names.*64"):
            build_feature_set(emb, names, cids, dim=8, expect=Expect(_synthetic.N_CTX, _synthetic.DIM_IN, n_genes))

    def test_ids_colliding_as_text_are_refused(self):
        emb, names, cids, n_genes = _synthetic.make(0, int_ids=True)
        cids2 = [cids[0], str(cids[0])] + cids[2:]       # 140 et "140"
        emb["140"], names["140"] = emb[cids[1]], names[cids[1]]
        with self.assertRaisesRegex(FeatureBuildError, "collision"):
            build_feature_set(emb, names, cids2, dim=8, expect=Expect(_synthetic.N_CTX, _synthetic.DIM_IN, n_genes))


if __name__ == "__main__":
    unittest.main(verbosity=2)
