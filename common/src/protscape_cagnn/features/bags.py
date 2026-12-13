"""Irregular gene -> instances bags, in the compact offsets/instances format.

WHY AN IRREGULAR FORMAT (§2.1)
------------------------------
A gene is not present in every context: bag sizes from 1 to 181 (median 70),
20 genes have a single context, NONE has all 207. A dense tensor
(14782, 207, d) would be huge and would invent absent instances. The
instances are stored concatenated, gene after gene, and ``offsets`` (``n_genes +
1`` entries, cumulative sizes) says where each bag starts.

WHY CHECKS THAT FAIL LOUDLY
---------------------------
This code never ran on the real file (6.9 GB, a third-party release). A silent
misalignment (names and rows shifted, duplicate within a context, different
dimension) would produce wrong features that nothing would flag afterwards.
The checks raise ``FeatureBuildError`` explicitly, not through ``assert``,
which ``python -O`` would remove.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Mapping, Sequence, Tuple

import numpy as np


class FeatureBuildError(ValueError):
    """An assumption about the embeddings file does not hold."""


@dataclass(frozen=True)
class Expect:
    """What the ProtScape file is supposed to contain (§2.1). Parameterisable for the tests."""

    n_contexts: int = 207
    dim_in: int = 1536
    n_genes: int = 14782


def resolve_key(mapping: Mapping, key, what: str):
    """``mapping[key]``, otherwise under the text (or integer) form of the same key.

    Why: the context identifiers of the release are INTEGERS in ``cell_ids``
    (the first real launch crashed because ``ctx_names`` contained them),
    while elsewhere (``TxGNN/legacy/local/coverage.py``) the same identifiers
    are also looked up as text. A key present under one form and absent under
    the other must neither fail with an obscure KeyError nor pass for absent;
    and if no form exists, the error says which ones were tried.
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
    """Checks the number of contexts, the dimension, the names/rows alignment, no duplicate.

    ``shapes``: ``cell_id -> shape`` of the context's tensor (read without loading the data).
    Each check names the faulty context (and gene) so that the entry can be
    found in the file.
    """
    if len(cell_ids) != expect.n_contexts:
        raise FeatureBuildError(f"{len(cell_ids)} contextes, {expect.n_contexts} attendus")
    if len(set(cell_ids)) != len(cell_ids):
        raise FeatureBuildError("duplicate context identifiers in cell_ids")
    if len({str(c) for c in cell_ids}) != len(cell_ids):
        # 1 and "1" are two distinct keys in Python but a single name in ctx_names.txt
        raise FeatureBuildError("context identifiers collide once converted to text (e.g. 1 and '1')")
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
    """Inverted gene -> instances index, vectorised.

    Returns ``(genes, offsets, order, ctx_index)``:

    * ``genes``: symbols sorted by code point (same order as ``sorted``);
    * ``offsets``: ``int64``, ``n_genes + 1`` entries;
    * ``order``: for each final instance, its row in the concatenation of the
      contexts (order of ``cell_ids``, then row order);
    * ``ctx_index``: ``int32``, index IN ``cell_ids`` of the context of origin.

    Why the sort is (gene, context): inside a bag the instances are in context
    order, which makes the output deterministic.
    """
    lens = [len(names[c]) for c in cell_ids]
    all_names = np.concatenate([np.asarray(list(names[c]), dtype=str) for c in cell_ids])
    ci_arr = np.repeat(np.arange(len(cell_ids), dtype=np.int32), lens)
    uniq, inv = np.unique(all_names, return_inverse=True)
    inv = inv.ravel()
    order = np.lexsort((ci_arr, inv))  # primary key: the gene; secondary: the context
    sizes = np.bincount(inv, minlength=len(uniq))
    offsets = np.zeros(len(uniq) + 1, dtype=np.int64)
    np.cumsum(sizes, out=offsets[1:])
    return uniq.tolist(), offsets, order, ci_arr[order]


def bag_sizes(offsets: np.ndarray) -> np.ndarray:
    return np.diff(offsets)


def bag_means(instances: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Mean per bag, ``(n_bags, dim)`` float64.

    Why ``reduceat`` and why non-empty bags are required: ``reduceat`` silently
    returns the row ``instances[offsets[i]]`` for an empty bag, which would
    produce a fake mean. No gene may be empty (minimum size 1, §2.1); this is
    checked.
    """
    sizes = bag_sizes(offsets)
    if sizes.min() < 1:
        raise FeatureBuildError("empty bag: the mean by reduceat would be wrong")
    if int(offsets[-1]) != instances.shape[0]:
        raise FeatureBuildError("offsets[-1] != nombre d'instances")
    sums = np.add.reduceat(instances, offsets[:-1], axis=0, dtype=np.float64)
    return sums / sizes[:, None]


def gather_bags(instances: np.ndarray, offsets: np.ndarray, ctx_index: np.ndarray, sel: np.ndarray):
    """Bags reordered or extracted: bag ``j`` of the result is bag ``sel[j]`` of the input.

    Why a single function for the extraction (matched genes) and the permutation
    (control): both are "take the bags ``sel`` in this order", and a bag is
    always moved WHOLE, with its ``ctx_index``.
    Returns ``(instances, offsets, ctx_index)``; ``sel`` may be shorter than the
    number of input bags.
    """
    sizes = np.diff(offsets)
    new_sizes = sizes[sel]
    new_offsets = np.zeros(len(sel) + 1, dtype=np.int64)
    np.cumsum(new_sizes, out=new_offsets[1:])
    total = int(new_offsets[-1])
    idx = np.repeat(offsets[:-1][sel] - new_offsets[:-1], new_sizes) + np.arange(total)
    return instances[idx], new_offsets, ctx_index[idx]
