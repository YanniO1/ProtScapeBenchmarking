"""Score les modeles sauvegardes avec la metrique « par maladie » de l'article (NON EXECUTE, NON TESTE sur GPU).

Pour chaque graine et chaque bras : recharge le modele affine (``finetune/model.pt`` + ``node_embs.pt``), score les paires
(medicament, indication, maladie) des listes de ``eval/paper_metric.py`` dans les DEUX sens, ecrit une ligne CSV par
(modele, sens, maladie, tirage), et recalcule l'AUPRC micro poolee (la metrique des journaux) sur le meme modele.

Rien n'est reentraine ; ``runs/``, ``logs/`` et ``features/`` ne sont ouverts qu'en lecture. Sorties dans ``--out-dir``.
Lancement : ``slurm/eval_paper_metric.sbatch`` (GPU). Agregation (CPU, sans modele) : ``--aggregate``.

COMMENT UN MODELE EST RECONSTRUIT (le meme code que ``runner/train.py``, sans entrainer)
----------------------------------------------------------------------------------------
``TxGNN`` + ``model_initialize`` avec les arguments de ``train.py`` ; puis selon le bras :
* A, B, C, F, G : rien de plus (``inp`` statique = ``node_embs.pt``) ;
* D, E : (E = D avec sacs permutes entre genes ; le plan est celui du bras) attention neuve branchee comme a l'affinage (``attach_trainable_attention``, avec les memes sacs), puis les poids
  de ``model.pt`` (cle ``injector.abmil.*``) ecrasent l'initialisation ; ``inp`` est RECALCULE par le hook a chaque
  passage a partir des poids de ``best_model`` (``node_embs.pt`` de D est celui de la derniere epoque, pas de la meilleure) ;
* J, K : ``H1Injector`` attache avec ``z`` et ``P`` factices, ecrases par ``model.pt`` (``layer2.h1_inject.*``).
``load_state_dict`` est STRICT : une architecture qui ne correspond pas echoue au lieu de scorer un modele faux.

SCORE : meme chemin que ``evaluate_fb`` (``model.model(G, g, g, pretrain_mode=False, mode='test')``) sur un graphe ne
contenant que la relation scoree ; chaque sens est passe SEPAREMENT, car le predicteur remplace en place l'embedding des
maladies (prototypes) relation apres relation : un graphe a deux sens melangerait les deux.
"""
from __future__ import annotations

import argparse
import csv
import gc
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from protscape_cagnn.eval.paper_metric import (ROW_FIELDS, build_lists, k_stats, random_rows, rows_from_scores,
                                               summarize, unique_pairs)
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[2])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

RUNS = Path(f"{_CAGNN_ROOT}/runs")
KG = f"{_CAGNN_ROOT}/kg1"
FEATURES = f"{_CAGNN_ROOT}/features"
TEST_SET = f"{_CAGNN_ROOT}/testset_pkg_seed1/test_edges_nodeid.csv"
ALL_ARMS = ["A", "B", "C", "D", "E", "F", "G", "J", "K"]
CANON = {"fwd": ("drug", "indication", "disease"), "rev": ("disease", "rev_indication", "drug")}


def finetune_dir(arm: str, seed: int, min_age_s: float = 300.0):
    """Dossier ``finetune/`` du modele, ou ``(None, raison)``. Les fichiers trop recents sont ignores (run en cours d'ecriture)."""
    cands = [RUNS / "arms" / f"TxGNN_{arm}_{seed}_pregenerated_test" / "finetune"]
    if arm == "A" and seed == 1:
        cands.insert(0, RUNS / "reimport" / "TxGNN_1_pregenerated_test" / "finetune")
    if arm == "A" and seed == 2:
        cands.append(RUNS / "A_seed2" / "TxGNN_2_pregenerated_test" / "finetune")
    for d in cands:
        if (d / "model.pt").exists() and (d / "node_embs.pt").exists():
            if time.time() - (d / "model.pt").stat().st_mtime < min_age_s:
                return None, f"{d} : modifie il y a moins de {int(min_age_s)} s (run en cours ?)"
            return d, ""
    return None, "pas de model.pt + node_embs.pt (run absent ou non termine)"


def read_logs(log_dir: str):
    """{(arm, graine): AUPRC micro du journal} pour les journaux COMPLETS (lecture seule)."""
    from protscape_cagnn.eval.log_parser import collect
    labels = {"reimport": ("A", 1), "A_seed2": ("A", 2)}
    out = {}
    for r in collect(Path(log_dir)):
        if r.get("status") != "complete" or r.get("test_micro_auprc") in (None, ""):
            continue
        key = (r.get("arm"), int(r["seed"])) if r.get("arm") and str(r.get("seed", "")).isdigit() else labels.get(str(r.get("label")))
        if key:
            out[key] = float(r["test_micro_auprc"])
    return out


def read_done(path: Path):
    if not path.exists():
        return set()
    with open(path) as fh:
        return {(r["arm"], r["direction"]) for r in csv.DictReader(fh)}


def append_csv(path: Path, fields, rows):
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields))
        if new:
            w.writeheader()
        w.writerows(rows)


def aggregate(out_dir: Path) -> None:
    """Resume (CPU) : moyenne sur maladies puis tirages, par (bras, sens, graine), puis moyenne et ecart-type sur graines."""
    rows = []
    for p in sorted(out_dir.glob("rows_*.csv")):
        with open(p) as fh:
            rows += list(csv.DictReader(fh))
    by = {}
    for r in rows:
        by.setdefault((r["arm"], r["direction"], int(r["seed"])), []).append(r)
    keys = ("auprc", "ap5", "ap10", "recall5", "recall10", "mrr10")
    per_seed = {k: summarize(v, keys) for k, v in by.items()}
    lines = []
    for (arm, d) in sorted({(a, d) for a, d, _ in per_seed}):
        seeds = sorted(s for a, dd, s in per_seed if (a, dd) == (arm, d))
        row = {"arm": arm, "direction": d, "n_seeds": len(seeds), "seeds": " ".join(map(str, seeds))}
        for k in keys:
            v = np.array([per_seed[(arm, d, s)][k] for s in seeds])
            row[f"{k}_mean"], row[f"{k}_sd"] = round(float(v.mean()), 4), round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 4)
        row["n_diseases"] = int(per_seed[(arm, d, seeds[0])]["n_diseases"])
        lines.append(row)
    if not lines:
        print("aucune ligne : rien a agreger")
        return
    with open(out_dir / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(lines[0]))
        w.writeheader()
        w.writerows(lines)
    for r in lines:
        print(f"{r['arm']:7s} {r['direction']:5s} graines {r['seeds']:11s} AUPRC {r['auprc_mean']:.4f} +- {r['auprc_sd']:.4f} | "
              f"AP@5 {r['ap5_mean']:.4f} AP@10 {r['ap10_mean']:.4f} R@5 {r['recall5_mean']:.4f} R@10 {r['recall10_mean']:.4f} MRR@10 {r['mrr10_mean']:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--arms", nargs="+", default=ALL_ARMS, choices=ALL_ARMS)
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--neg-seed", type=int, default=0, help="graine FIXE des negatifs, commune a tous les modeles")
    ap.add_argument("--pool", choices=["all", "indicated"], default="all",
                    help="all : tous les noeuds drug ; indicated : seulement ceux ayant au moins une indication dans le KG")
    ap.add_argument("--also-exclude", nargs="*", default=[], help="relations dont les medicaments sont aussi retires du reservoir (ex. contraindication)")
    ap.add_argument("--n-perm", type=int, default=30, help="ordres aleatoires par liste pour la reference « classement aleatoire »")
    ap.add_argument("--max-diseases", type=int, default=None, help="ESSAI : ne garder que les N premieres maladies")
    ap.add_argument("--out-dir", default=f"{_CAGNN_ROOT}/diagnostic/paper_metric")
    ap.add_argument("--log-dir", default=f"{_CAGNN_ROOT}/logs")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--min-age-s", type=float, default=300.0)
    ap.add_argument("--aggregate", action="store_true", help="CPU seulement : resume les CSV deja ecrits")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.aggregate:
        aggregate(out_dir)
        return

    os.environ.setdefault("CAGNN_EXCLUDE_REV", "1")
    sys.path.insert(0, f"{_CAGNN_ROOT}/CellAwareGNN")
    import dgl
    import torch
    from txgnn import TxData, TxGNN
    from txgnn.utils import evaluate_fb
    from protscape_cagnn.features.io import load_feature_dir
    from protscape_cagnn.injection.attach import attach_trainable_attention, make_abmil
    from protscape_cagnn.injection.h1 import attach_h1_injection
    from protscape_cagnn.injection.match import NTYPE, build_prime_index, load_node_table, match_symbols
    from protscape_cagnn.injection.plan import make_plan
    from protscape_cagnn.runner.arms import ARMS

    dev = torch.device(a.device)
    log_vals = read_logs(a.log_dir)
    feats_cache = {}

    for seed in a.seeds:
        if not (Path(KG) / f"pregenerated_test_{seed}_frac0.3").exists():
            print(f"[seed {seed}] decoupage absent, ignore", flush=True)
            continue
        torch.manual_seed(seed); np.random.seed(seed)
        t0 = time.time()
        data = TxData(data_folder_path=KG)
        data.prepare_split(split="pregenerated_test", seed=seed, no_kg=False, test_size=0.3, disease_eval_idx=TEST_SET)
        df, df_test = data.df, data.df_test
        # --- listes : positifs de test, indications connues (KG entier), reservoir, negatifs ---
        ind = df[df.relation == "indication"]
        known, indicated = {}, set()
        for x, y in zip(ind.x_idx.astype(float).astype(int), ind.y_idx.astype(float).astype(int)):
            known.setdefault(int(y), set()).add(int(x)); indicated.add(int(x))
        extra = {}
        for rel in a.also_exclude:
            r_ = df[df.relation == rel]
            for x, y in zip(r_.x_idx.astype(float).astype(int), r_.y_idx.astype(float).astype(int)):
                extra.setdefault(int(y), set()).add(int(x))
        n_drug = data.G.number_of_nodes("drug")
        pool = np.arange(n_drug) if a.pool == "all" else np.array(sorted(indicated))
        t = df_test[df_test.relation == "indication"]
        test_pos = {}
        for x, y in zip(t.x_idx.astype(float).astype(int), t.y_idx.astype(float).astype(int)):
            test_pos.setdefault(int(y), set()).add(int(x))
        if a.max_diseases:
            test_pos = dict(sorted(test_pos.items())[: a.max_diseases])
        lists = build_lists(test_pos, known, pool, a.draws, a.neg_seed, extra or None)
        keys = unique_pairs(lists)
        n_dis, k_mu, k_sd = k_stats([len(v) for v in test_pos.values()])
        print(f"[seed {seed}] {n_dis} maladies de test | k = {k_mu:.2f} +- {k_sd:.2f} (ddof=1) | reservoir {a.pool} : {len(pool)} medicaments | "
              f"{len(lists)} listes | {len(keys)} paires a scorer | prepare {time.time() - t0:.0f} s | article : 1169 maladies, 2.8 +- 3.2", flush=True)
        (out_dir / f"lists_seed{seed}.txt").write_text(
            f"seed {seed}\nn_diseases {n_dis}\nk_mean {k_mu:.4f}\nk_sd_ddof1 {k_sd:.4f}\npool {a.pool} {len(pool)}\n"
            f"draws {a.draws}\nneg_seed {a.neg_seed}\nalso_exclude {a.also_exclude}\nn_pairs {len(keys)}\n")
        drugs_k = (keys % 1_000_000).astype(np.int64)
        dis_k = (keys // 1_000_000).astype(np.int64)
        if not (out_dir / "rows_random.csv").exists():
            append_csv(out_dir / "rows_random.csv", ROW_FIELDS, random_rows(lists, a.n_perm))
        rows_path, pooled_path = out_dir / f"rows_seed{seed}.csv", out_dir / f"pooled_seed{seed}.csv"
        done = read_done(rows_path)

        for arm in a.arms:
            if (arm, "fwd") in done and (arm, "rev") in done:
                print(f"[seed {seed}] {arm} deja evalue, ignore", flush=True)
                continue
            d, why = finetune_dir(arm, seed, a.min_age_s)
            if d is None:
                print(f"[seed {seed}] {arm} ignore : {why}", flush=True)
                continue
            t1 = time.time()
            model = TxGNN(data=data, weight_bias_track=False, proj_name="paper_metric", exp_name=f"{arm}_{seed}", device=a.device)
            model.model_initialize(n_hid=100, n_inp=100, n_out=100, proto=True, proto_num=3, attention=False,
                                   sim_measure="all_nodes_profile", agg_measure="rarity")
            embs = torch.load(d / "node_embs.pt", map_location="cpu", weights_only=True)
            for nt, tens in embs.items():
                model.G.nodes[nt].data["inp"] = tens.detach().float()
            n_nodes = embs[NTYPE].shape[0]
            if arm in ("D", "E"):
                if "feats" not in feats_cache:
                    f = load_feature_dir(FEATURES)
                    fr, nr, _ = match_symbols(f.genes, build_prime_index(df, load_node_table(KG)))
                    feats_cache["feats"] = (f, fr, nr)
                f, fr, nr = feats_cache["feats"]
                plan = make_plan(ARMS[arm], f, fr, nr, seed)
                attach_trainable_attention(model.model, make_abmil(seed, 100).to(dev), torch.from_numpy(plan.instances),
                                           torch.from_numpy(plan.offsets), torch.from_numpy(plan.node_rows),
                                           embs[NTYPE].detach().float(), dev)
            elif arm in ("J", "K"):
                attach_h1_injection(model.model, torch.zeros(n_nodes, 100), torch.zeros(100, 100), dev)
            sd = torch.load(d / "model.pt", map_location="cpu", weights_only=True)
            model.model.load_state_dict(sd)          # STRICT
            model.model.eval()
            model.G = model.G.to(dev)
            G = model.G

            def score(direction):
                et = CANON[direction]
                empty = torch.empty(0, dtype=torch.int64)
                g_data = {e: (empty, empty) for e in G.canonical_etypes}
                src, dst = (drugs_k, dis_k) if direction == "fwd" else (dis_k, drugs_k)
                g_data[et] = (torch.as_tensor(src), torch.as_tensor(dst))
                g = dgl.heterograph(g_data, num_nodes_dict={nt: G.number_of_nodes(nt) for nt in G.ntypes}).to(dev)
                # garde-fou : le predicteur bascule en « mode entrainement » si le nombre de noeuds source interroges
                # egale celui des noeuds source de G pour cette relation
                n_q = int((g.out_degrees(etype=et) != 0).sum()); n_k = int((G.out_degrees(etype=et) != 0).sum())
                if n_q == n_k:
                    raise RuntimeError(f"{et} : {n_q} noeuds source interroges = {n_k} cles de G : le predicteur prendrait la branche d'entrainement")
                with torch.no_grad():
                    scores = model.model(G, g, g, pretrain_mode=False, mode="test")[0]
                return scores[et].reshape(-1).detach().cpu().numpy().astype(np.float64)

            for direction in ("fwd", "rev"):
                if (arm, direction) in done:
                    continue
                s = score(direction)
                rows = rows_from_scores(lists, keys, s, arm, seed, direction, tie_seed=a.neg_seed)
                append_csv(rows_path, ROW_FIELDS, rows)
                m = summarize(rows)
                print(f"[seed {seed}] {arm} {direction}: AUPRC {m['auprc']:.4f} | AP@5 {m['ap5']:.4f} AP@10 {m['ap10']:.4f} "
                      f"R@5 {m['recall5']:.4f} R@10 {m['recall10']:.4f} MRR@10 {m['mrr10']:.4f} | {len(rows)} lignes", flush=True)
            # sanity : AUPRC micro poolee de test (toutes relations, les deux sens), comme dans les journaux
            torch.manual_seed(seed)
            (_, _, _, micro_auprc, _, _), loss = evaluate_fb(model.model, model.g_test_pos, model.g_test_neg, G, model.dd_etypes, dev, False, mode="test")
            logv = log_vals.get((arm, seed))
            append_csv(pooled_path, ["arm", "seed", "model_dir", "pooled_micro_auprc", "log_micro_auprc", "diff", "test_loss"],
                       [{"arm": arm, "seed": seed, "model_dir": str(d), "pooled_micro_auprc": f"{micro_auprc:.4f}",
                         "log_micro_auprc": "" if logv is None else f"{logv:.4f}",
                         "diff": "" if logv is None else f"{micro_auprc - logv:+.4f}", "test_loss": f"{loss:.4f}"}])
            print(f"[seed {seed}] {arm} : AUPRC micro poolee recalculee {micro_auprc:.4f} | journal "
                  f"{'-' if logv is None else f'{logv:.4f}'} | {time.time() - t1:.0f} s | {d}", flush=True)
            del model, G, sd, embs
            gc.collect(); torch.cuda.empty_cache()
    aggregate(out_dir)


if __name__ == "__main__":
    main()
