"""Tests of ``eval/log_parser.py``.

The checks on the real logs are those set by the project: the control must give
0.7771, the patch 0.7822, the re-import 0.7976 (values of
docs/00-contexte.md §3.4 and §4.2, copied here without recomputation). The logs
in ``results/logs/`` are authoritative; if the folder is absent, these tests are
skipped rather than passing on nothing.

Written with ``unittest`` (stdlib): the base environment has no pytest, and
pytest collects these tests too.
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
        # §4.7: the printed macro is the unweighted mean of the six
        # relations. This is checked on the numbers read, without recomputing
        # them in the parser.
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
        # Two logs cancelled in the same second: hypothesis note. The third
        # (nopre_5238621, cancelled later) must NOT be grouped.
        for name in ("frac05_5238167.log", "frac05_5238248.log"):
            note = self.rows[name]["note"]
            self.assertIn("UNVERIFIED HYPOTHESIS", note, name)
            self.assertIn("5238167", note)
            self.assertIn("5238248", note)
        self.assertNotIn("HYPOTHESIS", self.rows["nopre_5238621.log"]["note"])

    def test_timing_log_is_not_a_result(self):
        r = self.rows["timing.log"]
        self.assertEqual(r["status"], "short_run")
        self.assertEqual(r["job"], "")

    def test_nopre_duplicates_flagged_and_kept(self):
        a, b = self.rows["nopre_5238166.log"], self.rows["nopre_5238247.log"]
        self.assertIn("duplicate", a["note"])
        self.assertIn("duplicate", b["note"])
        self.assertNotIn("duplicate", self.rows["frac05_5238622.log"]["note"])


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
        # The time limit message also contains CANCELLED: it must still be
        # classified as timeout, not as cancellation.
        self.assertEqual(r["status"], "timeout")


if __name__ == "__main__":
    unittest.main()
