"""Tests de ``eval/log_parser.py``.

Les contrôles sur les vrais logs sont ceux fixés par le projet : le
témoin doit donner 0,7771, le correctif 0,7822, le réimport 0,7976 (valeurs de
docs/00-contexte.md §3.4 et §4.2, recopiées ici sans être recalculées). Les
logs de ``results/logs/`` font foi ; si le dossier est absent, ces tests sont
ignorés plutôt que de passer à vide.

Écrit avec ``unittest`` (stdlib) : l'environnement de base n'a pas pytest, et
pytest collecte aussi ces tests.
"""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from protscape_cagnn.eval import log_parser as lp  # noqa: E402

LOGS = ROOT / "results" / "logs"


def _by_file(rows):
    return {r["file"]: r for r in rows}


@unittest.skipUnless(LOGS.is_dir(), "results/logs absent")
class RealLogs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = _by_file(lp.collect(LOGS))

    def test_control_values(self):
        for name, expected in [
            ("base_5236879.log", "0.7771"),
            ("exclrev_5241984.log", "0.7822"),
            ("reimport_5243225.log", "0.7976"),
        ]:
            r = self.rows[name]
            self.assertEqual(r["status"], "complete", name)
            self.assertEqual(r["test_micro_auprc"], expected, name)

    def test_other_known_values(self):
        self.assertEqual(self.rows["base_5236879.log"]["test_macro_auprc"], "0.7489")
        self.assertEqual(self.rows["frac05_5238622.log"]["test_micro_auprc"], "0.7781")
        self.assertEqual(self.rows["nopre_5238166.log"]["test_micro_auprc"], "0.7014")
        self.assertEqual(self.rows["nopre_5238247.log"]["test_micro_auprc"], "0.7038")

    def test_per_relation_auprc(self):
        r = self.rows["base_5236879.log"]
        v = float(r[lp._col("test_auprc", ("drug", "contraindication", "disease"))])
        self.assertAlmostEqual(v, 0.8330, places=4)
        v = float(r[lp._col("test_auprc", ("drug", "indication", "disease"))])
        self.assertAlmostEqual(v, 0.7823, places=4)

    def test_macro_is_mean_of_six_relations(self):
        # §4.7 : la macro imprimee est la moyenne non ponderee des six
        # relations. On le verifie sur les nombres lus, sans les recalculer
        # dans le parseur.
        for name in ("base_5236879.log", "exclrev_5241984.log", "reimport_5243225.log"):
            r = self.rows[name]
            vals = [float(r[lp._col("test_auprc", rel)]) for rel in lp.RELATIONS]
            self.assertAlmostEqual(sum(vals) / 6, float(r["test_macro_auprc"]), places=3, msg=name)

    def test_patch_state_and_split(self):
        self.assertEqual(self.rows["base_5236879.log"]["patch_exclude_rev"], "")  # log anterieur au correctif
        self.assertEqual(self.rows["exclrev_5241984.log"]["patch_exclude_rev"], "1")
        r = self.rows["reimport_5243225.log"]
        self.assertEqual(r["patch_exclude_rev"], "1")
        self.assertEqual(r["split"], "pregenerated_test")
        self.assertEqual((r["n_test"], r["n_train"], r["n_valid"]), ("2432104", "6909814", "531528"))

    def test_disease_centric_regime(self):
        r = self.rows["base_5236879.log"]
        self.assertAlmostEqual(float(r["disease_auprc_contraindication"]), 0.0846, places=4)
        self.assertEqual(r["disease_n_folds_contraindication"], "1084/1084")

    def test_interrupted_logs_have_no_metrics(self):
        for name in ("frac05_5238167.log", "frac05_5238248.log", "nopre_5238621.log"):
            r = self.rows[name]
            self.assertEqual(r["status"], "cancelled", name)
            self.assertEqual(r["test_micro_auprc"], "", name)
            self.assertTrue(r["cancelled_at"], name)

    def test_simultaneous_cancellations_are_hypothesis_only(self):
        # Deux logs annules a la meme seconde : note d'hypothese. Le troisieme
        # (nopre_5238621, annule plus tard) ne doit PAS etre rapproche.
        for name in ("frac05_5238167.log", "frac05_5238248.log"):
            note = self.rows[name]["note"]
            self.assertIn("HYPOTHESE NON VERIFIEE", note, name)
            self.assertIn("5238167", note)
            self.assertIn("5238248", note)
        self.assertNotIn("HYPOTHESE", self.rows["nopre_5238621.log"]["note"])

    def test_timing_log_is_not_a_result(self):
        r = self.rows["timing.log"]
        self.assertEqual(r["status"], "short_run")
        self.assertEqual(r["job"], "")

    def test_nopre_duplicates_flagged_and_kept(self):
        a, b = self.rows["nopre_5238166.log"], self.rows["nopre_5238247.log"]
        self.assertIn("doublon", a["note"])
        self.assertIn("doublon", b["note"])
        self.assertNotIn("doublon", self.rows["frac05_5238622.log"]["note"])


class Synthetic(unittest.TestCase):
    def _parse(self, text, name="x_1.log", **kw):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / name
            p.write_text(text)
            return lp.parse_log(p, **kw)

    def test_timestamp_prefix_is_ignored(self):
        t = ("14:57:03 Testing Loss 0.5 Testing Micro AUROC 0.6 Testing Micro AUPRC 0.7 "
             "Testing Macro AUROC 0.8 Testing Macro AUPRC 0.9\n")
        self.assertEqual(self._parse(t)["test_micro_auprc"], "0.7")

    def test_traceback_is_failed(self):
        r = self._parse("Starting pretraining...\nTraceback (most recent call last):\n  boom\n")
        self.assertEqual(r["status"], "failed")

    def test_no_signal_is_truncated_not_guessed(self):
        r = self._parse("Starting pretraining...\nEpoch: 0 Step: 20 LR: 0.00100 Loss 0.6\n")
        self.assertEqual(r["status"], "truncated")
        self.assertEqual(r["pretrain_last_step"], "20")

    def test_timeout(self):
        r = self._parse("slurmstepd: error: *** JOB 1 ON n1 CANCELLED AT 2026-01-01T00:00:00 DUE TO TIME LIMIT ***\n")
        # Le message de limite de temps contient aussi CANCELLED : il doit
        # tout de meme etre classe en timeout, pas en annulation.
        self.assertEqual(r["status"], "timeout")


if __name__ == "__main__":
    unittest.main()
