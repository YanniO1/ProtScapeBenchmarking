"""Tests des bras exploratoires J et K (``injection/h1.py``) avec les VRAIES couches ``HeteroRGCNLayer`` et le VRAI
``HeteroRGCN.forward`` / ``forward_minibatch`` de ``txgnn`` (le predicteur est remplace par un stub qui rend ``h``).

Ces bras ont ete decides APRES avoir vu les resultats des bras A a G : exploratoires (``TxGNN/docs/arms-jk.md``).
"""

import copy
import io
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import torch
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[3])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
UPSTREAM = Path(f"{_CAGNN_ROOT}/CellAwareGNN")
sys.path.insert(0, str(UPSTREAM))

import dgl  # noqa: E402

from protscape_cagnn.injection.h1 import (attach_h1_injection, build_z, calibrated_p_weight, h1_gene_rms,  # noqa: E402
                                          initial_p_weight, rms)
from protscape_cagnn.injection.plan import make_plan  # noqa: E402
from protscape_cagnn.runner.arms import ARMS, decode_task, jk_plan_tasks, task_id_for  # noqa: E402

try:
    from txgnn.model import HeteroRGCN, HeteroRGCNLayer
    HAVE_UPSTREAM = True
except Exception:  # pragma: no cover
    HAVE_UPSTREAM = False

GENE, DRUG = "gene/protein", "drug"
ET = ["drug_protein", "rev_drug_protein", "protein_protein"]
D = 8


def toy_graph(inp_gene=None, inp_drug=None):
    """D - g1 (cible) ; g1 - g2 (PPI, deux sens) ; aucun autre chemin. Noeuds : drug 0 ; genes 0 (g1) et 1 (g2)."""
    d = {(DRUG, "drug_protein", GENE): ([0], [0]), (GENE, "rev_drug_protein", DRUG): ([0], [0]),
         (GENE, "protein_protein", GENE): ([0, 1], [1, 0])}
    G = dgl.heterograph({k: (torch.tensor(a), torch.tensor(b)) for k, (a, b) in d.items()}, num_nodes_dict={DRUG: 1, GENE: 2})
    g = torch.Generator().manual_seed(3)
    gene, drug = torch.randn(2, D, generator=g), torch.randn(1, D, generator=g)   # toujours tires : les deux restent stables
    G.nodes[GENE].data["inp"] = gene if inp_gene is None else inp_gene.clone()
    G.nodes[DRUG].data["inp"] = drug if inp_drug is None else inp_drug.clone()
    return G


def make_stub(etypes=ET, d=D, seed=0):
    torch.manual_seed(seed)
    l1, l2 = HeteroRGCNLayer(d, d, etypes), HeteroRGCNLayer(d, d, etypes)
    return types.SimpleNamespace(layer1=l1, layer2=l2, attention=False, pred=lambda pos, G, h, *a, **k: (None, h))


def forward_full(stub, G):
    with torch.no_grad():
        return HeteroRGCN.forward(stub, G, None, return_h=True)


def z_for(n_genes, rows, seed=0):
    g = torch.Generator().manual_seed(seed)
    return build_z(n_genes, rows, torch.randn(len(rows), D, generator=g))


def inject(stub, z, scale=1.0, seed=1):
    w = initial_p_weight(seed, D) * scale
    return attach_h1_injection(stub, z, w, "cpu")


@unittest.skipUnless(HAVE_UPSTREAM, "txgnn introuvable")
class Toy(unittest.TestCase):
    def test_1_z_of_the_target_gene_now_reaches_the_drug(self):
        G = toy_graph()
        base = forward_full(make_stub(), G)[DRUG]
        stub = make_stub()
        inj = inject(stub, z_for(2, [0, 1]))
        h = forward_full(stub, G)[DRUG]
        self.assertGreater(float((h - base).abs().max()), 1e-4)   # l'injection change D
        # changer z[g1] change h2(D)
        z2 = inj.z.clone(); z2[0] += 1.0
        inj.z.copy_(z2)
        h_pert = forward_full(stub, G)[DRUG]
        self.assertGreater(float((h_pert - h).abs().max()), 1e-4)

    def test_without_the_injection_inp_of_g1_never_reaches_D_the_claim_of_step_0(self):
        stub = make_stub()
        G = toy_graph()
        h0 = forward_full(stub, G)[DRUG]
        p1 = G.nodes[GENE].data["inp"].clone(); p1[0] += 1.0
        h1 = forward_full(stub, toy_graph(p1))[DRUG]
        p2 = G.nodes[GENE].data["inp"].clone(); p2[1] += 1.0
        h2 = forward_full(stub, toy_graph(p2))[DRUG]
        self.assertEqual(float((h1 - h0).abs().max()), 0.0)
        self.assertGreater(float((h2 - h0).abs().max()), 1e-4)

    def test_2_with_P_equal_to_zero_the_output_is_identical_to_arm_A(self):
        G = toy_graph()
        a = forward_full(make_stub(), G)
        stub = make_stub()
        inject(stub, z_for(2, [0, 1]), scale=0.0)
        j = forward_full(stub, G)
        for k in a:
            self.assertTrue(torch.equal(a[k], j[k]), k)

    def test_hook_adds_after_leaky_relu_not_before(self):
        # ajouter P(z) a la sortie brute de layer1 serait different de leaky_relu(h1) + P(z)
        G = toy_graph()
        stub = make_stub(); inj = inject(stub, z_for(2, [0, 1]))
        with torch.no_grad(), G.local_scope():
            h1 = torch.nn.functional.leaky_relu(stub.layer1(G, {t: G.nodes[t].data["inp"] for t in G.ntypes})[GENE])
            expected_in = h1 + inj.P(inj.z)
            seen = {}
            stub.layer2.register_forward_pre_hook(lambda m, a: seen.update(h=a[1][GENE].clone()))  # apres notre hook
            HeteroRGCN.forward(stub, G, None, return_h=True)
        self.assertTrue(torch.allclose(seen["h"], expected_in, atol=1e-6))


@unittest.skipUnless(HAVE_UPSTREAM, "txgnn introuvable")
class Bigger(unittest.TestCase):
    @staticmethod
    def graph(n_drug=40, n_gene=90, seed=0):
        rng = np.random.default_rng(seed)
        dp = np.unique(np.stack([rng.integers(0, n_drug, 160), rng.integers(0, n_gene, 160)]), axis=1)
        pp = np.unique(np.stack([rng.integers(0, n_gene, 220), rng.integers(0, n_gene, 220)]), axis=1)
        pp = pp[:, pp[0] != pp[1]]
        pp = np.concatenate([pp, pp[::-1]], axis=1)
        data = {(DRUG, "drug_protein", GENE): (torch.tensor(dp[0]), torch.tensor(dp[1])),
                (GENE, "rev_drug_protein", DRUG): (torch.tensor(dp[1]), torch.tensor(dp[0])),
                (GENE, "protein_protein", GENE): (torch.tensor(pp[0]), torch.tensor(pp[1]))}
        G = dgl.heterograph(data, num_nodes_dict={DRUG: n_drug, GENE: n_gene})
        g = torch.Generator().manual_seed(seed)
        G.nodes[GENE].data["inp"] = torch.randn(n_gene, D, generator=g)
        G.nodes[DRUG].data["inp"] = torch.randn(n_drug, D, generator=g)
        return G

    def setUp(self):
        self.G = self.graph()
        self.rows = list(range(0, 90, 2))                       # genes couverts : un sur deux
        self.stub = make_stub()
        inject(self.stub, z_for(90, self.rows), scale=3.0)

    def test_3_minibatch_with_full_neighbours_equals_the_full_graph_forward(self):
        full = forward_full(self.stub, self.G)
        sampler = dgl.dataloading.MultiLayerFullNeighborSampler(2)
        seeds = {DRUG: torch.arange(40), GENE: torch.arange(90)}
        loader = dgl.dataloading.DataLoader(self.G, seeds, sampler, batch_size=13, shuffle=True, drop_last=False)
        non_identity, checked = 0, 0
        for input_nodes, output_nodes, blocks in loader:
            blocks[0].srcdata["inp"] = {t: self.G.nodes[t].data["inp"][blocks[0].srcnodes[t].data[dgl.NID]]
                                        for t in blocks[0].srctypes}
            nid = blocks[1].srcnodes[GENE].data[dgl.NID]
            non_identity += int(not torch.equal(nid, torch.arange(len(nid))))
            with torch.no_grad():
                _, _, h, _ = HeteroRGCN.forward_minibatch(self.stub, None, None, blocks, self.G)
            for t in (DRUG, GENE):
                if t in h and t in output_nodes:
                    self.assertTrue(torch.allclose(h[t], full[t][output_nodes[t]], atol=1e-5), t)
                    checked += len(output_nodes[t])
        self.assertGreater(non_identity, 0, "aucun lot ou NID differe de la position locale : test vide")
        self.assertEqual(checked, 130)

    def test_selecting_z_by_local_position_instead_of_original_id_would_be_detected(self):
        sampler = dgl.dataloading.MultiLayerFullNeighborSampler(2)
        loader = dgl.dataloading.DataLoader(self.G, {GENE: torch.arange(90)}, sampler, batch_size=13, shuffle=True)
        full = forward_full(self.stub, self.G)
        inj = self.stub.layer2.h1_inject
        worst = 0.0
        for _, output_nodes, blocks in loader:
            blocks[0].srcdata["inp"] = {t: self.G.nodes[t].data["inp"][blocks[0].srcnodes[t].data[dgl.NID]] for t in blocks[0].srctypes}
            with torch.no_grad():
                h1 = torch.nn.functional.leaky_relu(self.stub.layer1(blocks[0], blocks[0].srcdata["inp"])[GENE])
                wrong = h1 + inj.P(inj.z[: h1.shape[0]])          # positions locales : FAUX
                right = h1 + inj.P(inj.z[blocks[1].srcnodes[GENE].data[dgl.NID]])
            worst = max(worst, float((wrong - right).abs().max()))
        self.assertGreater(worst, 1e-3)

    def test_6_P_receives_a_nonzero_gradient_in_both_phases_and_is_in_the_optimizers(self):
        inj = self.stub.layer2.h1_inject
        params = list(self.stub.layer1.parameters()) + list(self.stub.layer2.parameters())
        self.assertTrue(any(p is inj.P.weight for p in params))
        for phase in ("minibatch", "full"):
            for p in params:
                p.grad = None
            opt = torch.optim.AdamW(params, lr=1e-3)  # reconstruit a chaque phase, comme TxGNN
            self.assertTrue(any(p is inj.P.weight for g in opt.param_groups for p in g["params"]))
            if phase == "full":
                h = HeteroRGCN.forward(self.stub, self.G, None, return_h=True)
            else:
                sampler = dgl.dataloading.MultiLayerFullNeighborSampler(2)
                _, out, blocks = next(iter(dgl.dataloading.DataLoader(self.G, {DRUG: torch.arange(40)}, sampler, batch_size=40)))
                blocks[0].srcdata["inp"] = {t: self.G.nodes[t].data["inp"][blocks[0].srcnodes[t].data[dgl.NID]] for t in blocks[0].srctypes}
                _, _, h, _ = HeteroRGCN.forward_minibatch(self.stub, None, None, blocks, self.G)
            sum(v.pow(2).sum() for v in h.values()).backward()
            self.assertGreater(float(inj.P.weight.grad.abs().max()), 0.0, phase)
            self.assertEqual(inj.z.grad, None)   # z est un tampon : gele
            opt.step()

    def test_6_save_load_keeps_P_and_z_and_the_best_model_copy_uses_its_own_P(self):
        inj = self.stub.layer2.h1_inject
        with torch.no_grad():
            inj.P.weight.add_(0.05)
        ref = forward_full(self.stub, self.G)
        buf = io.BytesIO(); torch.save(self.stub.layer2.state_dict(), buf); buf.seek(0)
        sd = torch.load(buf, weights_only=True)
        self.assertIn("h1_inject.P.weight", sd)
        self.assertIn("h1_inject.z", sd)
        fresh = make_stub(seed=0)
        fresh.layer1.load_state_dict(self.stub.layer1.state_dict())
        inject(fresh, torch.zeros(90, D), scale=1.0, seed=99)   # autre P, autre z : doivent etre ECRASES par le chargement
        fresh.layer2.load_state_dict(sd)
        got = forward_full(fresh, self.G)
        for k in ref:
            self.assertTrue(torch.equal(ref[k], got[k]), k)
        # copie profonde (best_model) : son propre P, insensible a la suite de l'entrainement
        best = copy.deepcopy(self.stub)
        with torch.no_grad():
            inj.P.weight.mul_(0.0)
        after = forward_full(best, self.G)
        for k in ref:
            self.assertTrue(torch.equal(ref[k], after[k]), k)
        self.assertIsNot(best.layer2.h1_inject, inj)


@unittest.skipUnless(HAVE_UPSTREAM, "txgnn introuvable")
class SeedsAndCalibration(unittest.TestCase):
    def test_4_same_seed_shared_weights_and_next_rng_draw_identical_in_A_J_K(self):
        G = Bigger.graph()
        rows = np.arange(0, 90, 2)
        mean = np.random.default_rng(7).standard_normal((len(rows), D)).astype(np.float32)

        class F:  # LoadedFeatures minimal
            pass
        F.mean = mean
        plans = {k: make_plan(ARMS[k], F, np.arange(len(rows)), rows, perm_seed=5) for k in "JK"}
        out = {}
        for arm in "AJK":
            torch.manual_seed(11)
            stub = make_stub(seed=11)       # reinitialise le generateur global et tire les poids partages
            torch.manual_seed(11)
            _ = torch.rand(1)                # etat commun avant l'injection
            if arm != "A":
                z = build_z(90, rows, plans[arm].mean)
                target = h1_gene_rms(stub.layer1, G, rows)
                w, _, _ = calibrated_p_weight(5, z, target, rows)
                attach_h1_injection(stub, z, w, "cpu")
            out[arm] = (copy.deepcopy(stub.layer1.state_dict()), {k: v.clone() for k, v in stub.layer2.state_dict().items() if "h1_inject" not in k},
                        torch.rand(4))
        for arm in "JK":
            for k in out["A"][0]:
                self.assertTrue(torch.equal(out["A"][0][k], out[arm][0][k]), (arm, k))
            for k in out["A"][1]:
                self.assertTrue(torch.equal(out["A"][1][k], out[arm][1][k]), (arm, k))
            self.assertTrue(torch.equal(out["A"][2], out[arm][2]), f"le tirage suivant differe pour {arm}")

    def test_calibration_makes_rms_of_Pz_equal_to_rms_of_h1_on_covered_genes(self):
        G = Bigger.graph()
        rows = np.arange(0, 90, 3)
        stub = make_stub(seed=2)
        z = z_for(90, rows, seed=4)
        target = h1_gene_rms(stub.layer1, G, rows)
        w, before, factor = calibrated_p_weight(5, z, target, rows)
        rz = rms(z[torch.as_tensor(rows)] @ w.T)
        self.assertAlmostEqual(rz / target, 1.0, delta=1e-5)
        self.assertGreater(before, 0)
        self.assertAlmostEqual(before * factor, target, delta=1e-6 * target)
        # h1 manuel
        with torch.no_grad(), G.local_scope():
            h = torch.nn.functional.leaky_relu(stub.layer1(G, {t: G.nodes[t].data["inp"] for t in G.ntypes})[GENE])
        self.assertAlmostEqual(target, rms(h[torch.as_tensor(rows)]), delta=1e-6)
        self.assertEqual(len([k for k in G.nodes[GENE].data.keys() if k.startswith("Wh_")]), 0)  # G non pollue

    def test_5_K_is_a_true_permutation_of_J_uncovered_are_zero_and_it_is_arm_Bs_permutation(self):
        rows = np.array([3, 4, 9, 10, 15, 20, 21])
        mean = np.random.default_rng(2).standard_normal((7, D)).astype(np.float32)

        class F:
            pass
        F.mean = np.vstack([mean, mean[:2]])   # lignes de features 0..6 utilisees
        fr = np.arange(7)
        pj, pk, pb = (make_plan(ARMS[k], F, fr, rows, perm_seed=4) for k in "JKB")
        zj, zk = build_z(30, rows, pj.mean), build_z(30, rows, pk.mean)
        unc = np.setdiff1d(np.arange(30), rows)
        self.assertEqual(float(zj[unc].abs().sum()), 0.0)
        self.assertEqual(float(zk[unc].abs().sum()), 0.0)
        self.assertEqual(sorted(map(tuple, zj[rows].tolist())), sorted(map(tuple, zk[rows].tolist())))  # memes vecteurs
        self.assertTrue(all(not torch.equal(zj[r], zk[r]) for r in rows))                               # aucun point fixe
        self.assertAlmostEqual(rms(zj[rows]), 1.0, places=5)
        self.assertAlmostEqual(rms(zk[rows]), 1.0, places=5)
        self.assertTrue(np.array_equal(pk.mean, pb.mean))          # meme permutation que B, a graine egale


class ArmDefinitions(unittest.TestCase):
    def test_flags_and_indices(self):
        J, K = ARMS["J"], ARMS["K"]
        self.assertEqual((J.source, J.permuted, J.attention, J.h1_route, J.needs_features), ("h1_mean", False, False, True, True))
        self.assertEqual((K.source, K.permuted, K.attention, K.h1_route, K.needs_features), ("h1_mean", True, False, True, True))
        self.assertFalse(any(ARMS[k].h1_route for k in "ABCDEFG"))
        for seed in range(1, 6):
            self.assertEqual(task_id_for("J", seed), 35 + (seed - 1) * 2)
            self.assertEqual(task_id_for("K", seed), 36 + (seed - 1) * 2)
        self.assertEqual(jk_plan_tasks(), list(range(35, 45)))
        self.assertEqual([(decode_task(i).arm.key, decode_task(i).seed) for i in (35, 36, 44)], [("J", 1), ("K", 1), ("K", 5)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
