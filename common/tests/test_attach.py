"""Tests de ``injection/attach.py`` et ``injection/plan.py``.

Un faux ``HeteroRGCN`` reproduit le contrat que le branchement exploite dans TxGNN :
``model(G, neg_G, pretrain_mode=..., mode=...)`` lit ``G.nodes[...].data['inp']`` ; la
boucle d'affinage cree un AdamW sur ``model.parameters()`` ; le meilleur modele est une
``copy.deepcopy``. Rien ici n'importe ``txgnn``.
"""

import copy
import sys
import unittest
from pathlib import Path

import dgl
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import _synthetic  # noqa: E402
from protscape_cagnn.features.bags import Expect, bag_means  # noqa: E402
from protscape_cagnn.features.build import build_feature_set  # noqa: E402
from protscape_cagnn.features.io import LoadedFeatures  # noqa: E402
from protscape_cagnn.injection import attach  # noqa: E402
from protscape_cagnn.injection.abmil import ABMIL  # noqa: E402
from protscape_cagnn.injection.plan import make_plan  # noqa: E402
from protscape_cagnn.runner.arms import ARMS  # noqa: E402

NT = "gene/protein"
N_NODES, DIM = 8, 100
NODE_ROWS = torch.tensor([1, 2, 4, 6])          # 4 noeuds couverts ; 0, 3, 5, 7 gardent leur Xavier
SIZES = [1, 3, 5, 2]


class FakeRGCN(nn.Module):
    """Meme contrat d'appel que HeteroRGCN.forward : (G, neg_G, ..., pretrain_mode, mode)."""

    def __init__(self):
        super().__init__()
        self.head = nn.Linear(DIM, 1)

    def forward(self, G, neg_G=None, eval_pos_G=None, pretrain_mode=False, mode="train"):
        return self.head(G.nodes[NT].data["inp"])


def _graph():
    return dgl.heterograph({(NT, "ppi", NT): (torch.tensor([0, 1]), torch.tensor([1, 2]))}, num_nodes_dict={NT: N_NODES})


def _setup(seed=0):
    torch.manual_seed(seed)
    G = _graph()
    base = torch.empty(N_NODES, DIM)
    nn.init.xavier_uniform_(base)
    G.nodes[NT].data["inp"] = nn.Parameter(base.clone(), requires_grad=False)  # comme initialize_node_embedding
    offsets = torch.tensor([0] + SIZES).cumsum(0)
    instances = torch.randn(int(offsets[-1]), DIM)
    return G, base, instances, offsets


class StaticInjection(unittest.TestCase):
    def test_only_covered_rows_change_and_no_grad(self):
        G, base, _, _ = _setup()
        feats = torch.randn(4, DIM)
        out = attach.write_static(G, base, NODE_ROWS, feats)
        self.assertFalse(out.requires_grad)
        got = G.nodes[NT].data["inp"]
        self.assertTrue(torch.equal(got[NODE_ROWS], feats))
        keep = torch.tensor([0, 3, 5, 7])
        self.assertTrue(torch.equal(got[keep], base[keep]))  # le meme Xavier que le bras A

    def test_attention_init_does_not_consume_global_rng(self):
        torch.manual_seed(123)
        a = torch.rand(5)
        torch.manual_seed(123)
        attach.make_abmil(seed=3)
        self.assertTrue(torch.equal(a, torch.rand(5)))

    def test_attention_init_is_reproducible_and_seed_dependent(self):
        w = lambda s: attach.make_abmil(s).V.weight  # noqa: E731
        self.assertTrue(torch.equal(w(1), w(1)))
        self.assertFalse(torch.equal(w(1), w(2)))


class TrainableAttention(unittest.TestCase):
    def setUp(self):
        self.G, self.base, self.instances, self.offsets = _setup()
        self.model = FakeRGCN()
        self.abmil = attach.make_abmil(1)
        self.inj = attach.attach_trainable_attention(self.model, self.abmil, self.instances, self.offsets,
                                                     NODE_ROWS, self.base, torch.device("cpu"))
        self.target = torch.randn(N_NODES, 1)

    def _epoch(self, model, opt):
        opt.zero_grad()
        loss = ((model(self.G, None, pretrain_mode=False, mode="train") - self.target) ** 2).mean()
        loss.backward()
        opt.step()

    def test_attention_params_are_in_model_parameters(self):  # §7.4, piege 3, sans toucher a TxGNN.py
        ids = {id(p) for p in self.model.parameters()}
        self.assertTrue(all(id(p) in ids for p in self.abmil.parameters()))

    def test_attention_trains_through_the_hook(self):  # pieges 1 et 2 ensemble, sur 3 passages
        before = [p.detach().clone() for p in self.abmil.parameters()]
        opt = torch.optim.AdamW(self.model.parameters(), lr=5e-2)  # comme TxGNN.finetune
        for _ in range(3):
            self._epoch(self.model, opt)
        for p in self.abmil.parameters():
            self.assertIsNotNone(p.grad)
            self.assertGreater(float(p.grad.abs().sum()), 0.0)
        self.assertTrue(all(not torch.equal(b, p.detach()) for b, p in zip(before, self.abmil.parameters())))

    def test_uncovered_rows_keep_xavier_during_training(self):
        opt = torch.optim.AdamW(self.model.parameters(), lr=5e-2)
        self._epoch(self.model, opt)
        keep = torch.tensor([0, 3, 5, 7])
        self.assertTrue(torch.equal(self.G.nodes[NT].data["inp"][keep], self.base[keep]))

    def test_best_model_copy_uses_its_own_attention(self):
        """deepcopy (best_model) doit evaluer avec SES poids, pas ceux de l'attention courante."""
        opt = torch.optim.AdamW(self.model.parameters(), lr=5e-2)
        self._epoch(self.model, opt)
        best = copy.deepcopy(self.model)
        self.assertIsNot(best.injector.abmil, self.model.injector.abmil)
        ref = best(self.G).detach().clone()
        with torch.no_grad():  # l'attention courante continue d'evoluer apres la copie
            for p in self.model.injector.abmil.parameters():
                p.add_(torch.randn_like(p))
        self.assertTrue(torch.allclose(best(self.G), ref))
        self.assertFalse(torch.allclose(self.model(self.G), ref))

    def test_buffers_are_not_saved_in_state_dict(self):
        keys = set(self.model.state_dict())
        self.assertIn("injector.abmil.V.weight", keys)
        for k in ("instances", "offsets", "node_rows", "base"):
            self.assertNotIn(f"injector.{k}", keys)

    def test_hook_holds_no_closure(self):
        self.assertIsNone(attach._refresh_inp_hook.__closure__)  # ne capture ni G ni l'attention

    def test_no_nn_parameter_in_the_written_features(self):
        self.model(self.G)
        self.assertFalse(isinstance(self.G.nodes[NT].data["inp"], nn.Parameter))
        self.assertTrue(self.G.nodes[NT].data["inp"].requires_grad)  # relie a l'attention : le gradient peut passer


class Plan(unittest.TestCase):
    def setUp(self):
        emb, names, cids, n_genes = _synthetic.make(0)
        fs = build_feature_set(emb, names, cids, dim=8, expect=Expect(_synthetic.N_CTX, _synthetic.DIM_IN, n_genes))
        self.feats = LoadedFeatures(fs.genes, fs.offsets, fs.instances, fs.ctx_index, fs.mean)
        self.frows = np.arange(2, len(fs.genes) - 3)               # quelques genes sans noeud
        self.nrows = np.arange(100, 100 + len(self.frows))

    def test_arm_a_has_no_plan(self):
        self.assertIsNone(make_plan(ARMS["A"], self.feats, self.frows, self.nrows, 1))

    def test_c_is_the_plain_mean_of_covered_genes(self):
        p = make_plan(ARMS["C"], self.feats, self.frows, self.nrows, 1)
        self.assertTrue(np.array_equal(p.mean, self.feats.mean[self.frows]))
        self.assertTrue(np.array_equal(p.node_rows, self.nrows))

    def test_b_is_a_permutation_without_fixed_point_of_c(self):
        c = make_plan(ARMS["C"], self.feats, self.frows, self.nrows, 1).mean
        b = make_plan(ARMS["B"], self.feats, self.frows, self.nrows, 1).mean
        self.assertTrue(np.array_equal(np.sort(b, axis=0), np.sort(c, axis=0)))   # meme distribution
        self.assertTrue(np.all(np.any(b != c, axis=1)))                           # aucun gene ne garde le sien

    def test_d_bags_restricted_to_covered_genes_and_e_is_the_control(self):
        d = make_plan(ARMS["D"], self.feats, self.frows, self.nrows, 1)
        e = make_plan(ARMS["E"], self.feats, self.frows, self.nrows, 1)
        self.assertEqual(len(d.offsets), len(self.frows) + 1)
        self.assertTrue(np.allclose(bag_means(d.instances, d.offsets), self.feats.mean[self.frows], atol=1e-5))
        # E = les sacs de B : la moyenne des sacs de E est la moyenne permutee de B (meme graine)
        b = make_plan(ARMS["B"], self.feats, self.frows, self.nrows, 1).mean
        self.assertTrue(np.allclose(bag_means(e.instances, e.offsets), b, atol=1e-5))
        self.assertEqual(e.instances.shape, d.instances.shape)


if __name__ == "__main__":
    unittest.main(verbosity=2)
