"""Tests de ``runner/arms.py`` : composition des bras et decodage du tableau SLURM."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from protscape_cagnn.eval import log_parser as lp  # noqa: E402
from protscape_cagnn.runner.arms import (ARM_ORDER, ARMS, EXPLORATORY, N_BASE_TASKS, N_TASKS, SEEDS,  # noqa: E402
                                         decode_task, exploratory_plan_tasks, reduced_plan_tasks,
                                         slurm_array_spec, task_id_for)


class Arms(unittest.TestCase):
    def test_25_tasks_are_a_bijection_on_arm_x_seed(self):
        got = {(c.arm.key, c.seed) for c in map(decode_task, range(N_BASE_TASKS))}
        self.assertEqual(len(got), 25)
        self.assertEqual(got, {(a, s) for a in "ABCDE" for s in SEEDS})

    def test_seed_major_order_gives_complete_seeds_first(self):
        self.assertEqual([decode_task(i).arm.key for i in range(5)], list("ABCDE"))
        self.assertEqual({decode_task(i).seed for i in range(5)}, {1})
        self.assertEqual({decode_task(i).seed for i in range(5, 10)}, {2})

    def test_matches_the_bash_formula_used_in_documentation(self):
        for i in range(N_BASE_TASKS):
            c = decode_task(i)
            self.assertEqual((c.seed, c.arm.key), (SEEDS[i // 5], ARM_ORDER[i % 5]))

    def test_out_of_range_is_refused(self):
        for bad in (-1, 45):
            with self.assertRaises(ValueError):
                decode_task(bad)

    def test_arm_composition_follows_the_2026_12_09_decision(self):
        A, B, C, D, E = (ARMS[k] for k in "ABCDE")
        self.assertFalse(A.injects)
        self.assertEqual((B.source, B.permuted, B.attention), ("mean", True, False))
        self.assertEqual((C.source, C.permuted, C.attention), ("mean", False, False))
        self.assertEqual((D.source, D.permuted, D.attention), ("bags", False, True))
        self.assertEqual((E.source, E.permuted, E.attention), ("bags", True, True))

    def test_d_and_e_share_attention_init_and_b_e_share_permutation(self):
        d, e = decode_task(3), decode_task(4)
        self.assertEqual((d.arm.key, e.arm.key, d.seed), ("D", "E", e.seed))
        self.assertEqual(d.abmil_seed, e.abmil_seed)
        self.assertEqual(decode_task(1).perm_seed, e.perm_seed)  # B et E, meme graine

    def test_reference_protocol_flags(self):
        c = decode_task(0)
        self.assertEqual((c.split, c.test_size, c.epochs, c.exclude_rev), ("pregenerated_test", 0.3, 500, True))


class ExploratoryArms(unittest.TestCase):
    """F et G : indices a partir de 25, A..E inchanges. Bras decides apres les resultats (exploratoires)."""

    def test_old_indices_are_unchanged(self):
        self.assertEqual([(decode_task(i).arm.key, decode_task(i).seed) for i in (0, 1, 3, 4, 5, 13, 24)],
                         [("A", 1), ("B", 1), ("D", 1), ("E", 1), ("A", 2), ("D", 3), ("E", 5)])
        self.assertEqual(N_BASE_TASKS, 25)
        self.assertEqual(N_TASKS, 45)   # 35 -> 45 : J et K ajoutes (indices 35 a 44)

    def test_formula_25_plus_2_seed_minus_1_plus_0_for_F_1_for_G(self):
        for seed in SEEDS:
            for k, arm in enumerate("FG"):
                i = 25 + (seed - 1) * 2 + k
                c = decode_task(i)
                self.assertEqual((c.arm.key, c.seed), (arm, seed))
                self.assertEqual(task_id_for(arm, seed), i)

    def test_ten_FG_tasks_are_a_bijection_on_FG_x_seeds_and_do_not_collide_with_AE(self):
        got = {(decode_task(i).arm.key, decode_task(i).seed) for i in range(25, 35)}
        self.assertEqual(got, {(a, s) for a in "FG" for s in SEEDS})
        self.assertTrue(got.isdisjoint({(decode_task(i).arm.key, decode_task(i).seed) for i in range(25)}))

    def test_task_id_for_inverts_decode_for_all_tasks(self):
        for i in range(N_TASKS):
            c = decode_task(i)
            self.assertEqual(task_id_for(c.arm.key, c.seed), i)

    def test_exploratory_set_and_exact_array_for_seeds_1_to_3(self):
        self.assertEqual(EXPLORATORY, frozenset("FGJK"))
        self.assertEqual(exploratory_plan_tasks(), [25, 26, 27, 28, 29, 30])
        self.assertEqual(slurm_array_spec(exploratory_plan_tasks()), "25-30")

    def test_sbatch_header_documents_F_and_G_rows(self):
        txt = (ROOT / "slurm" / "run_arm.sbatch").read_text()
        for i in exploratory_plan_tasks():
            c = decode_task(i)
            self.assertRegex(txt, rf"(?<!\d){i}\s+\|\s+{c.arm.key}\s+\|\s+{c.seed}\b", f"tache {i} absente du tableau")


class ReducedPlan(unittest.TestCase):
    def test_eleven_tasks_a_to_d_seeds_1_to_3_without_a_seed_1(self):
        tasks = reduced_plan_tasks()
        got = [(decode_task(i).arm.key, decode_task(i).seed) for i in tasks]
        self.assertEqual(len(tasks), 11)
        self.assertEqual(set(got), {(a, s) for a in "ABCD" for s in (1, 2, 3)} - {("A", 1)})
        self.assertNotIn("E", {a for a, _ in got})
        self.assertNotIn(("A", 1), got)
        self.assertEqual(len(set(got)), 11)

    def test_exact_array_spec(self):
        self.assertEqual(slurm_array_spec(reduced_plan_tasks()), "1-3,5-8,10-13")
        self.assertEqual(slurm_array_spec([4]), "4")
        self.assertEqual(slurm_array_spec([0, 1, 3]), "0-1,3")

    def test_sbatch_array_line_matches_the_plan_and_keeps_the_cap_of_4(self):
        txt = (ROOT / "slurm" / "run_arm.sbatch").read_text()
        lines = [l for l in txt.splitlines() if l.startswith("#SBATCH --array=")]
        self.assertEqual(lines, ["#SBATCH --array=" + slurm_array_spec(reduced_plan_tasks()) + "%4"])

    def test_sbatch_header_table_matches_decode(self):
        txt = (ROOT / "slurm" / "run_arm.sbatch").read_text()
        for i in reduced_plan_tasks():
            c = decode_task(i)
            self.assertRegex(txt, rf"(?<!\d){i}\s+\|\s+{c.arm.key}\s+\|\s+{c.seed}\b", f"tache {i} absente ou fausse dans le tableau")


class ParserKnowsTheArm(unittest.TestCase):
    def test_arm_line_is_parsed(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "arm_7_123.log"
            p.write_text("Running: split=pregenerated_test, seed=2, model=TxGNN\nArm: D | seed=2 | x\n")
            row = lp.parse_log(p)
        self.assertEqual((row["arm"], row["seed"], row["label"], row["job"]), ("D", "2", "arm_7", "123"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
