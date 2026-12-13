"""THE TEST THAT MATTERS: does the finetuning gradient reach the ABMIL weights?

Reference: docs/00-contexte.md §7.4 ("Three implementation traps") and
§9 ("test_abmil_grad.py -- THE TEST THAT MATTERS").

The trap of point 1 raises NO error at all: ``nn.Parameter(abmil(bags))``
detaches the computation graph, the attention becomes inert, and arm E runs
for 31 hours while being indistinguishable from arm D. A test that only passed
one way would prove nothing, so this file contains both cases:

(a) the FAULTY version ``nn.Parameter(abmil(bags))``: the check
    ``assert_abmil_trains`` must FAIL, and fail for the right reason
    (no gradient on the ABMIL weights), not for an unrelated error;
(b) the CORRECT version (``injection.inject.write_inp`` recomputed at every
    iteration, ``abmil.parameters()`` in the optimizer): the same check must
    PASS.

Everything runs on CPU with small tensors, with no SLURM job. The faulty
version exists only in THIS file: ``tests/test_no_detach.py`` forbids
``nn.Parameter(`` in ``src/``.

Run:  python -I tests/test_abmil_grad.py   (``protscape`` conda env)
"""

import sys
import unittest
from pathlib import Path

import dgl
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from protscape_cagnn.injection.abmil import ABMIL, EXPECTED_N_PARAMS  # noqa: E402
from protscape_cagnn.injection.inject import write_inp  # noqa: E402
from protscape_cagnn.injection.optimizer import build_finetune_optimizer  # noqa: E402

NTYPE = "gene/protein"
DIM = 100
N_NODES = 6
SIZES = [1, 3, 5, 2]                 # sacs de taille 1 inclus (§2.1 : minimum 1)
ROWS = torch.tensor([0, 2, 3, 5])    # noeuds ProtScape ; 1 et 4 gardent leur Xavier
N_STEPS = 3


def _setup(seed=0):
    """Mini-graphe, sacs, base Xavier gelee, tete et cible factices."""
    torch.manual_seed(seed)
    G = dgl.heterograph({(NTYPE, "ppi", NTYPE): (torch.tensor([0, 1, 2]), torch.tensor([1, 2, 3]))},
                        num_nodes_dict={NTYPE: N_NODES})
    offsets = torch.tensor([0] + SIZES).cumsum(0)
    instances = torch.randn(int(offsets[-1]), DIM)
    base = torch.empty(N_NODES, DIM)
    nn.init.xavier_uniform_(base)                 # gelee : requires_grad=False
    head = nn.Linear(DIM, 1)                      # remplace TxGNN : lit 'inp' puis calcule une perte
    target = torch.randn(N_NODES, 1)
    return G, instances, offsets, base, head, target


def _loss(G, head, target):
    """Perte qui LIT G.nodes[...].data['inp'] directement, comme l'affinage (§7.3)."""
    return ((head(G.nodes[NTYPE].data["inp"]) - target) ** 2).mean()


# --- The two versions of a finetuning iteration ---------------------------

def step_correct(G, abmil, instances, offsets, base, head, target, opt):
    """Correct version: raw tensor, recomputed at every iteration (§7.4, 1 and 2)."""
    opt.zero_grad()
    write_inp(G, NTYPE, base, ROWS, abmil(instances, offsets))
    _loss(G, head, target).backward()
    opt.step()


def step_faulty(G, abmil, instances, offsets, base, head, target, opt):
    """FAULTY version, never to be copied into src/ (§7.4, 1).

    ``nn.Parameter(...)`` turns the ABMIL output into a new leaf:
    the computation history is cut, no error is raised.
    """
    opt.zero_grad()
    leaf = nn.Parameter(abmil(instances, offsets))          # <-- le piege
    G.nodes[NTYPE].data["inp"] = base.index_copy(0, ROWS, leaf)
    _loss(G, head, target).backward()
    opt.step()


def assert_abmil_trains(step_fn, abmil_in_optimizer=True):
    """Check common to both cases: ABMIL receives a gradient AND its weights move.

    Two distinct checks, because there are two distinct traps:
    ``.grad`` absent or zero (point 1, detachment); weights static despite a
    gradient (point 3, ABMIL outside the optimizer).
    """
    G, instances, offsets, base, head, target = _setup()
    abmil = ABMIL(dim=DIM)
    before = [p.detach().clone() for p in abmil.parameters()]
    if abmil_in_optimizer:
        opt = build_finetune_optimizer(head.parameters(), abmil, lr=5e-2)
    else:                                         # reproduit le depot amont (§7.4, piege 3)
        opt = torch.optim.Adam(head.parameters(), lr=5e-2)

    for _ in range(N_STEPS):
        step_fn(G, abmil, instances, offsets, base, head, target, opt)
        for name, p in abmil.named_parameters():
            if p.grad is None or float(p.grad.abs().sum()) == 0.0:
                raise AssertionError(
                    f"no gradient on ABMIL weight '{name}': the computation graph is "
                    f"cut between ABMIL and the loss (§7.4, trap 1)")
    moved = [not torch.equal(b, p.detach()) for b, p in zip(before, abmil.parameters())]
    if not all(moved):
        raise AssertionError("some ABMIL weights did not move despite the gradient (§7.4, trap 3)")


class AbmilGradient(unittest.TestCase):
    def test_a_faulty_version_is_detected(self):
        """(a) nn.Parameter(abmil(bags)): the check must fail on the missing gradient."""
        with self.assertRaisesRegex(AssertionError, "no gradient on ABMIL weight"):
            assert_abmil_trains(step_faulty)

    def test_b_correct_version_passes(self):
        """(b) tenseur brut recalcule a chaque iteration + optimiseur complet : doit passer."""
        assert_abmil_trains(step_correct)

    # --- Extra guards: prevent (a) and (b) from passing for the wrong reasons.

    def test_faulty_version_leaves_abmil_weights_inert(self):
        """In the faulty version the weights are strictly unchanged: the attention is inert."""
        G, instances, offsets, base, head, target = _setup()
        abmil = ABMIL(dim=DIM)
        before = [p.detach().clone() for p in abmil.parameters()]
        opt = build_finetune_optimizer(head.parameters(), abmil, lr=5e-2)
        for _ in range(N_STEPS):
            step_faulty(G, abmil, instances, offsets, base, head, target, opt)
        self.assertTrue(all(torch.equal(b, p.detach()) for b, p in zip(before, abmil.parameters())))

    def test_faulty_version_does_not_raise(self):
        """The trap is silent: no exception, which is why this test is needed (§7.4)."""
        G, instances, offsets, base, head, target = _setup()
        abmil = ABMIL(dim=DIM)
        opt = build_finetune_optimizer(head.parameters(), abmil)
        step_faulty(G, abmil, instances, offsets, base, head, target, opt)  # ne doit rien lever

    def test_missing_optimizer_registration_is_detected(self):
        """Trap 3: gradient present but ABMIL absent from the optimizer -> static weights.

        The gradient exists (the correct version does write the raw tensor): only
        the second check of ``assert_abmil_trains`` must trigger.
        """
        with self.assertRaisesRegex(AssertionError, "did not move despite the gradient"):
            assert_abmil_trains(step_correct, abmil_in_optimizer=False)

    def test_reusing_output_across_iterations_fails(self):
        """Trap 2: the ABMIL output computed once does not survive backward()."""
        G, instances, offsets, base, head, target = _setup()
        abmil = ABMIL(dim=DIM)
        out = abmil(instances, offsets)                       # calcule UNE fois
        with self.assertRaises(RuntimeError):
            for _ in range(2):
                write_inp(G, NTYPE, base, ROWS, out)
                _loss(G, head, target).backward()

    def test_non_protscape_nodes_keep_their_xavier(self):
        """Identical partition between arms (§8): the non-ProtScape nodes do not change."""
        G, instances, offsets, base, head, target = _setup()
        abmil = ABMIL(dim=DIM)
        inp = write_inp(G, NTYPE, base, ROWS, abmil(instances, offsets))
        keep = torch.tensor([1, 4])
        self.assertTrue(torch.equal(inp[keep], base[keep]))
        self.assertFalse(torch.equal(inp[ROWS], base[ROWS]))

    def test_parameter_count_matches_section_2_3(self):
        """53,248 parameters (§2.3): same size as the announced att256 head."""
        self.assertEqual(sum(p.numel() for p in ABMIL(dim=DIM).parameters()), EXPECTED_N_PARAMS)
        self.assertEqual(EXPECTED_N_PARAMS, 53248)

    def test_attention_is_a_softmax_per_bag(self):
        """A size-1 bag returns its single instance: the attention sums to 1 per bag."""
        torch.manual_seed(0)
        abmil = ABMIL(dim=DIM)
        instances = torch.randn(1 + 181, DIM)                 # tailles 1 et 181 (§2.1)
        offsets = torch.tensor([0, 1, 182])
        out = abmil(instances, offsets)
        self.assertEqual(tuple(out.shape), (2, DIM))
        self.assertTrue(torch.allclose(out[0], instances[0], atol=1e-6))


if __name__ == "__main__":
    unittest.main(verbosity=2)
