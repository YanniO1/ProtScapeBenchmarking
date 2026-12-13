"""Sacs irreguliers gene -> instances, au format compact offsets/instances.

POURQUOI UN FORMAT IRREGULIER (§2.1)
------------------------------------
Un gene n'est pas present dans tous les contextes : tailles de sac de 1 a 181
(mediane 70), 20 genes n'ont qu'un contexte, AUCUN n'a les 207. Un tenseur
dense (14782, 207, d) serait enorme et inventerait des instances absentes. On
stocke les instances concatenees, gene apres gene, et ``offsets`` (``n_genes +
1`` entrees, cumul des tailles) dit ou commence chaque sac.

POURQUOI DES VERIFICATIONS QUI ECHOUENT A VOIX HAUTE
----------------------------------------------------
Ce code n'a jamais tourne sur le vrai fichier (6,9 Go, une release tierce). Un
desalignement silencieux (noms et lignes decales, doublon dans un contexte,
dimension differente) fabriquerait des features fausses que rien ne signalerait
ensuite. Les controles levent ``FeatureBuildError`` explicitement, et non via
``assert``, que ``python -O`` supprimerait.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Mapping, Sequence, Tuple

import numpy as np


class FeatureBuildError(ValueError):
    """Une hypothese sur le fichier d'embeddings n'est pas verifiee."""


@dataclass(frozen=True)
class Expect:
    """Ce que le fichier ProtScape est cense contenir (§2.1). Parametrable pour les tests."""

    n_contexts: int = 207
    dim_in: int = 1536
    n_genes: int = 14782


def resolve_key(mapping: Mapping, key, what: str):
    """``mapping[key]``, sinon sous la forme texte (ou entiere) de la meme cle.

    Pourquoi : les identifiants de contexte de la release sont des ENTIERS dans
    ``cell_ids`` (le premier lancement reel a plante parce que ``ctx_names`` en
    contenait), alors qu'ailleurs (``TxGNN/legacy/local/coverage.py``) les memes
    identifiants sont cherches aussi sous forme de texte. Une cle presente sous une
    forme et absente sous l'autre ne doit ni echouer par KeyError obscure ni passer
    pour absente ; et si aucune forme n'existe, l'erreur dit lesquelles ont ete essayees.
    """
    candidates = [key, str(key)]
    if isinstance(key, str) and key.lstrip("-").isdigit():
        candidates.append(int(key))
    for c in candidates:
        if c in mapping:
            return mapping[c]
    raise FeatureBuildError(f"contexte {key!r} absent de {what} (cles essayees : {candidates!r})")


def validate_inputs(shapes: Mapping[str, Tuple[int, ...]], names: Mapping[str, Sequence[str]],
                    cell_ids: Sequence[str], expect: Expect = Expect()) -> None:
    """Verifie nombre de contextes, dimension, alignement noms/lignes, absence de doublon.

    ``shapes`` : ``cell_id -> shape`` du tenseur du contexte (lu sans charger les donnees).
    Chaque controle nomme le contexte (et le gene) fautif pour qu'on puisse
    retrouver l'entree dans le fichier.
    """
    if len(cell_ids) != expect.n_contexts:
        raise FeatureBuildError(f"{len(cell_ids)} contextes, {expect.n_contexts} attendus")
    if len(set(cell_ids)) != len(cell_ids):
        raise FeatureBuildError("identifiants de contexte en double dans cell_ids")
    if len({str(c) for c in cell_ids}) != len(cell_ids):
        # 1 et "1" sont deux cles distinctes en Python mais un seul nom dans ctx_names.txt
        raise FeatureBuildError("identifiants de contexte en collision une fois convertis en texte (ex. 1 et '1')")
    for cid in cell_ids:
        if cid not in shapes or cid not in names:
            raise FeatureBuildError(f"contexte {cid!r} absent de embeddings ou de protein_names")
        shape = tuple(shapes[cid])
        if len(shape) != 2 or shape[1] != expect.dim_in:
            raise FeatureBuildError(f"contexte {cid!r} : forme {shape}, dimension {expect.dim_in} attendue")
        if len(names[cid]) != shape[0]:
            raise FeatureBuildError(
                f"contexte {cid!r} : {len(names[cid])} noms pour {shape[0]} lignes d'embeddings "
                f"(len(names[cid]) != emb[cid].shape[0])")
        seen = set()
        for g in names[cid]:
            if g in seen:
                raise FeatureBuildError(f"contexte {cid!r} : gene {g!r} present deux fois")
            seen.add(g)


def build_index(names: Mapping[str, Sequence[str]], cell_ids: Sequence[str]):
    """Index inverse gene -> instances, vectorise.

    Renvoie ``(genes, offsets, order, ctx_index)`` :

    * ``genes`` : symboles tries par point de code (meme ordre que ``sorted``) ;
    * ``offsets`` : ``int64``, ``n_genes + 1`` entrees ;
    * ``order`` : pour chaque instance finale, sa ligne dans la concatenation
      des contextes (ordre de ``cell_ids``, puis ordre des lignes) ;
    * ``ctx_index`` : ``int32``, indice DANS ``cell_ids`` du contexte d'origine.

    Pourquoi le tri est (gene, contexte) : a l'interieur d'un sac les instances
    sont dans l'ordre des contextes, ce qui rend la sortie deterministe.
    """
    lens = [len(names[c]) for c in cell_ids]
    all_names = np.concatenate([np.asarray(list(names[c]), dtype=str) for c in cell_ids])
    ci_arr = np.repeat(np.arange(len(cell_ids), dtype=np.int32), lens)
    uniq, inv = np.unique(all_names, return_inverse=True)
    inv = inv.ravel()
    order = np.lexsort((ci_arr, inv))  # cle principale : le gene ; secondaire : le contexte
    sizes = np.bincount(inv, minlength=len(uniq))
    offsets = np.zeros(len(uniq) + 1, dtype=np.int64)
    np.cumsum(sizes, out=offsets[1:])
    return uniq.tolist(), offsets, order, ci_arr[order]


def bag_sizes(offsets: np.ndarray) -> np.ndarray:
    return np.diff(offsets)


def bag_means(instances: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Moyenne par sac, ``(n_sacs, dim)`` float64.

    Pourquoi ``reduceat`` et pourquoi on exige des sacs non vides : ``reduceat``
    renvoie silencieusement la ligne ``instances[offsets[i]]`` pour un sac vide,
    ce qui fabriquerait une fausse moyenne. Aucun gene ne doit etre vide (taille
    minimale 1, §2.1) ; on le verifie.
    """
    sizes = bag_sizes(offsets)
    if sizes.min() < 1:
        raise FeatureBuildError("sac vide : la moyenne par reduceat serait fausse")
    if int(offsets[-1]) != instances.shape[0]:
        raise FeatureBuildError("offsets[-1] != nombre d'instances")
    sums = np.add.reduceat(instances, offsets[:-1], axis=0, dtype=np.float64)
    return sums / sizes[:, None]


def gather_bags(instances: np.ndarray, offsets: np.ndarray, ctx_index: np.ndarray, sel: np.ndarray):
    """Sacs reordonnes ou extraits : le sac ``j`` du resultat est le sac ``sel[j]`` de l'entree.

    Pourquoi une seule fonction pour l'extraction (genes apparies) et la
    permutation (temoin) : les deux sont « prendre les sacs ``sel`` dans cet
    ordre », et un sac est toujours deplace EN ENTIER, avec son ``ctx_index``.
    Renvoie ``(instances, offsets, ctx_index)`` ; ``sel`` peut etre plus court que
    le nombre de sacs d'entree.
    """
    sizes = np.diff(offsets)
    new_sizes = sizes[sel]
    new_offsets = np.zeros(len(sel) + 1, dtype=np.int64)
    np.cumsum(new_sizes, out=new_offsets[1:])
    total = int(new_offsets[-1])
    idx = np.repeat(offsets[:-1][sel] - new_offsets[:-1], new_sizes) + np.arange(total)
    return instances[idx], new_offsets, ctx_index[idx]
