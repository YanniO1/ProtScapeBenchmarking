"""LE TEST QUI COMPTE : le gradient de l'affinage atteint-il les poids ABMIL ?

Reference : docs/00-contexte.md §7.4 (« Trois pieges d'implementation ») et
§9 (« test_abmil_grad.py — LE TEST QUI COMPTE »).

Le piege du point 1 ne leve AUCUNE erreur : ``nn.Parameter(abmil(bags))``
detache le graphe de calcul, l'attention devient inerte, et le bras E tourne
31 heures en etant indiscernable du bras D. Un test qui ne passerait que dans
un sens ne prouverait rien, donc ce fichier contient les deux cas :

(a) la version FAUTIVE ``nn.Parameter(abmil(bags))`` : le controle
    ``assert_abmil_trains`` doit ECHOUER, et echouer pour la bonne raison
    (absence de gradient sur les poids ABMIL), pas pour une erreur annexe ;
(b) la version CORRECTE (``injection.inject.write_inp`` recalcule a chaque
    iteration, ``abmil.parameters()`` dans l'optimiseur) : le meme controle doit
    PASSER.

Tout s'execute sur CPU avec de petits tenseurs, sans job SLURM. La version
fautive n'existe que dans CE fichier : ``tests/test_no_detach.py`` interdit
``nn.Parameter(`` dans ``src/``.

Lancer :  python -I tests/test_abmil_grad.py   (env conda ``protscape``)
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


# --- Les deux versions d'une iteration d'affinage ---------------------------

def step_correct(G, abmil, instances, offsets, base, head, target, opt):
    """Version correcte : tenseur brut, recalcule a chaque iteration (§7.4, 1 et 2)."""
    opt.zero_grad()
    write_inp(G, NTYPE, base, ROWS, abmil(instances, offsets))
    _loss(G, head, target).backward()
    opt.step()


def step_faulty(G, abmil, instances, offsets, base, head, target, opt):
    """Version FAUTIVE, a ne jamais copier dans src/ (§7.4, 1).

    ``nn.Parameter(...)`` fait de la sortie d'ABMIL une nouvelle feuille :
    l'historique de calcul est coupe, aucune erreur n'est levee.
    """
    opt.zero_grad()
    leaf = nn.Parameter(abmil(instances, offsets))          # <-- le piege
    G.nodes[NTYPE].data["inp"] = base.index_copy(0, ROWS, leaf)
    _loss(G, head, target).backward()
    opt.step()


def assert_abmil_trains(step_fn, abmil_in_optimizer=True):
    """Controle commun aux deux cas : ABMIL recoit un gradient ET ses poids bougent.

    Deux verifications distinctes, parce qu'il y a deux pieges distincts :
    ``.grad`` absent ou nul (point 1, detachement) ; poids immobiles malgre un
    gradient (point 3, ABMIL hors de l'optimiseur).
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
                    f"aucun gradient sur le poids ABMIL '{name}' : le graphe de calcul est "
                    f"coupe entre ABMIL et la perte (§7.4, piege 1)")
    moved = [not torch.equal(b, p.detach()) for b, p in zip(before, abmil.parameters())]
    if not all(moved):
        raise AssertionError("des poids ABMIL n'ont pas bouge malgre le gradient (§7.4, piege 3)")


class AbmilGradient(unittest.TestCase):
    def test_a_faulty_version_is_detected(self):
        """(a) nn.Parameter(abmil(bags)) : le controle doit echouer sur l'absence de gradient."""
        with self.assertRaisesRegex(AssertionError, "aucun gradient sur le poids ABMIL"):
            assert_abmil_trains(step_faulty)

    def test_b_correct_version_passes(self):
        """(b) tenseur brut recalcule a chaque iteration + optimiseur complet : doit passer."""
        assert_abmil_trains(step_correct)

    # --- Gardes complementaires : empechent que (a) et (b) passent pour de mauvaises raisons.

    def test_faulty_version_leaves_abmil_weights_inert(self):
        """Dans la version fautive les poids sont strictement inchanges : l'attention est inerte."""
        G, instances, offsets, base, head, target = _setup()
        abmil = ABMIL(dim=DIM)
        before = [p.detach().clone() for p in abmil.parameters()]
        opt = build_finetune_optimizer(head.parameters(), abmil, lr=5e-2)
        for _ in range(N_STEPS):
            step_faulty(G, abmil, instances, offsets, base, head, target, opt)
        self.assertTrue(all(torch.equal(b, p.detach()) for b, p in zip(before, abmil.parameters())))

    def test_faulty_version_does_not_raise(self):
        """Le piege est silencieux : aucune exception, c'est pourquoi il faut ce test (§7.4)."""
        G, instances, offsets, base, head, target = _setup()
        abmil = ABMIL(dim=DIM)
        opt = build_finetune_optimizer(head.parameters(), abmil)
        step_faulty(G, abmil, instances, offsets, base, head, target, opt)  # ne doit rien lever

    def test_missing_optimizer_registration_is_detected(self):
        """Piege 3 : gradient present mais ABMIL absent de l'optimiseur -> poids immobiles.

        Le gradient existe (la version correcte ecrit bien le tenseur brut) : seul
        le second controle de ``assert_abmil_trains`` doit se declencher.
        """
        with self.assertRaisesRegex(AssertionError, "n'ont pas bouge"):
            assert_abmil_trains(step_correct, abmil_in_optimizer=False)

    def test_reusing_output_across_iterations_fails(self):
        """Piege 2 : la sortie d'ABMIL calculee une fois ne survit pas a backward()."""
        G, instances, offsets, base, head, target = _setup()
        abmil = ABMIL(dim=DIM)
        out = abmil(instances, offsets)                       # calcule UNE fois
        with self.assertRaises(RuntimeError):
            for _ in range(2):
                write_inp(G, NTYPE, base, ROWS, out)
                _loss(G, head, target).backward()

    def test_non_protscape_nodes_keep_their_xavier(self):
        """Partition identique entre bras (§8) : les noeuds hors ProtScape ne changent pas."""
        G, instances, offsets, base, head, target = _setup()
        abmil = ABMIL(dim=DIM)
        inp = write_inp(G, NTYPE, base, ROWS, abmil(instances, offsets))
        keep = torch.tensor([1, 4])
        self.assertTrue(torch.equal(inp[keep], base[keep]))
        self.assertFalse(torch.equal(inp[ROWS], base[ROWS]))

    def test_parameter_count_matches_section_2_3(self):
        """53 248 parametres (§2.3) : meme taille que la tete att256 annoncee."""
        self.assertEqual(sum(p.numel() for p in ABMIL(dim=DIM).parameters()), EXPECTED_N_PARAMS)
        self.assertEqual(EXPECTED_N_PARAMS, 53248)

    def test_attention_is_a_softmax_per_bag(self):
        """Un sac de taille 1 renvoie son unique instance : l'attention somme a 1 par sac."""
        torch.manual_seed(0)
        abmil = ABMIL(dim=DIM)
        instances = torch.randn(1 + 181, DIM)                 # tailles 1 et 181 (§2.1)
        offsets = torch.tensor([0, 1, 182])
        out = abmil(instances, offsets)
        self.assertEqual(tuple(out.shape), (2, DIM))
        self.assertTrue(torch.allclose(out[0], instances[0], atol=1e-6))


if __name__ == "__main__":
    unittest.main(verbosity=2)
