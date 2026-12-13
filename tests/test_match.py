"""Tests de ``injection/match.py`` : appariement par symbole en majuscules (§2.3, coverage.py)."""

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from protscape_cagnn.injection.match import build_prime_index, load_node_table, match_symbols  # noqa: E402
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[2])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)


class Match(unittest.TestCase):
    def test_uppercase_join_and_order(self):
        feat_rows, node_rows, rep = match_symbols(["tnf", "APOE", "Brca1"], {"TNF": [7], "APOE": [3], "BRCA1": [11]})
        self.assertEqual(feat_rows.tolist(), [0, 1, 2])
        self.assertEqual(node_rows.tolist(), [7, 3, 11])
        self.assertEqual(rep.n_matched, 3)
        self.assertEqual((rep.unmatched, rep.ambiguous_protscape, rep.ambiguous_prime), ([], [], {}))

    def test_unmatched_symbols_are_reported_not_dropped_silently(self):
        feat_rows, node_rows, rep = match_symbols(["A", "ZZZ", "B"], {"A": [1], "B": [2]})
        self.assertEqual(feat_rows.tolist(), [0, 2])
        self.assertEqual(rep.unmatched, ["ZZZ"])
        self.assertIn("sans noeud 1", rep.summary())

    def test_ambiguity_is_never_guessed(self):
        # un symbole PrimeKG -> deux noeuds ; deux symboles ProtScape -> meme cle majuscule
        feat_rows, node_rows, rep = match_symbols(["DUP", "x", "X", "OK"], {"DUP": [1, 2], "X": [5], "OK": [9]})
        self.assertEqual(feat_rows.tolist(), [3])
        self.assertEqual(rep.ambiguous_prime, {"DUP": [1, 2]})
        self.assertEqual(sorted(rep.ambiguous_protscape), ["X", "x"])

    def test_two_genes_on_one_node_are_reported_and_dropped(self):
        # identifiant NCBI partage : preprocess_kg fusionne les deux symboles en un noeud ; aucun n'est choisi
        feat_rows, node_rows, rep = match_symbols(["A", "B", "C"], {"A": [4], "B": [4], "C": [6]})
        self.assertEqual(feat_rows.tolist(), [2])
        self.assertEqual(node_rows.tolist(), [6])
        self.assertEqual(rep.shared_node, {4: ["A", "B"]})
        self.assertEqual(rep.n_matched, 1)

    def test_build_prime_index_joins_df_ids_with_node_table(self):
        # model.df : ids en texte flottant ("9796.0"), idx en flottant, AUCUNE colonne de nom
        df = pd.DataFrame({
            "x_type": ["gene/protein", "drug", "gene/protein", "gene/protein"],
            "x_id": ["7124.0", "DB00945", "348.0", "672.0"],
            "x_idx": ["7.0", "1.0", "3.0", "4.0"],
            "y_type": ["disease", "gene/protein", "gene/protein", "disease"],
            "y_id": ["1234", "7124.0", "672.0", "99"],
            "y_idx": ["2.0", "7.0", "4.0", "5.0"],
        })
        # node.csv : ids sans ".0", symboles en casse quelconque, un noeud absent du graphe (ZZZ), un autre type
        nodes = pd.DataFrame({
            "node_id": ["7124", "348", "672", "555", "DB00945"],
            "node_type": ["gene/protein"] * 4 + ["drug"],
            "node_name": ["tnf", "APOE", "BRCA1", "ZZZ", "aspirin"],
        })
        self.assertEqual(build_prime_index(df, nodes), {"TNF": [7], "APOE": [3], "BRCA1": [4]})

    def test_build_prime_index_keeps_shared_id_symbols_apart(self):
        # deux symboles, un meme node_id : meme idx, c'est match_symbols qui le signale
        df = pd.DataFrame({"x_type": ["gene/protein"], "x_id": ["10.0"], "x_idx": ["0.0"],
                           "y_type": ["disease"], "y_id": ["1"], "y_idx": ["0.0"]})
        nodes = pd.DataFrame({"node_id": ["10", "10"], "node_type": ["gene/protein"] * 2, "node_name": ["AA", "BB"]})
        self.assertEqual(build_prime_index(df, nodes), {"AA": [0], "BB": [0]})

    def test_inconsistent_id_to_idx_is_refused(self):
        df = pd.DataFrame({"x_type": ["gene/protein", "gene/protein"], "x_id": ["10.0", "10.0"], "x_idx": ["0.0", "1.0"],
                           "y_type": ["d", "d"], "y_id": ["1", "2"], "y_idx": ["0.0", "1.0"]})
        nodes = pd.DataFrame({"node_id": ["10"], "node_type": ["gene/protein"], "node_name": ["AA"]})
        with self.assertRaises(ValueError):
            build_prime_index(df, nodes)


KG1 = Path(f"{_CAGNN_ROOT}/kg1")
FEATURES = Path(f"{_CAGNN_ROOT}/features/genes.txt")


@unittest.skipUnless((KG1 / "node.csv").exists() and (KG1 / "kg_directed.csv").exists() and FEATURES.exists(),
                     "vraies donnees absentes (kg1 ou features/genes.txt)")
class RealData(unittest.TestCase):
    """Structure REELLE : node.csv (tabulations) + kg_directed.csv (ce que TxData met dans model.df). CPU, sans entrainement."""

    @classmethod
    def setUpClass(cls):
        df = pd.read_csv(KG1 / "kg_directed.csv", dtype=str, usecols=["x_type", "x_id", "y_type", "y_id", "x_idx", "y_idx"])
        cls.nodes = load_node_table(str(KG1))
        cls.index = build_prime_index(df, cls.nodes)
        cls.genes = [g.strip() for g in FEATURES.read_text().splitlines() if g.strip()]

    def test_node_name_is_the_symbol_not_the_ncbi_id(self):
        names = self.nodes.loc[self.nodes["node_type"] == "gene/protein", "node_name"]
        self.assertFalse(names.str.fullmatch(r"\d+").any())

    def test_14782_genes_matched_without_ambiguity(self):
        _, _, rep = match_symbols(self.genes, self.index)
        print("\n" + rep.summary())
        self.assertEqual(rep.n_matched, 14782)
        self.assertEqual((rep.unmatched, rep.ambiguous_protscape, rep.ambiguous_prime, rep.shared_node), ([], [], {}, {}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
