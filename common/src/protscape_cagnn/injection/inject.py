"""Writing the ProtScape features into the graph (``G.nodes[...].data['inp']``).

WHY THIS FUNCTION IS ONE LINE SURROUNDED BY JUSTIFICATION
----------------------------------------------------------
Finetuning reads the features by direct access to the tensor
``G.nodes[ntype].data['inp']`` (§7.3). For the drug-disease loss's gradient to
reach the attention weights, the **raw tensor** produced by ABMIL must be
placed there, keeping its computation history. The trap
(§7.4, point 1): ``nn.Parameter(abmil(bags))`` creates a new leaf and
cuts that link without raising an error. This module therefore never uses
``nn.Parameter``; ``tests/test_no_detach.py`` checks this over all of ``src/``.
"""

from __future__ import annotations

import torch


def write_inp(G, ntype: str, base: torch.Tensor, rows: torch.Tensor,
              abmil_out: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Places ``scale * abmil_out`` at the ``rows`` rows of ``base`` and writes it into ``G``.

    Why ``index_copy`` out of place: writing in place into ``base`` (a frozen
    leaf, ``requires_grad=False``) would make the operation impossible or
    silently take it off the graph. Out of place, the result stays linked to
    ``abmil_out`` and therefore to the ABMIL weights.

    Why ``base`` is kept for the non-ProtScape nodes: 12,828
    ``gene/protein`` nodes keep their Xavier, the partition stays identical
    between arms B, C and D (§8).

    Why ``scale``: rescaling to the targeted type's Xavier scale (§7.1) is a
    scalar factor; it multiplies without cutting the graph.

    To be called **at every iteration** (§7.4, point 2): ``backward()`` frees the
    graph, an output reused from one iteration to the next raises an error.
    """
    inp = base.index_copy(0, rows, scale * abmil_out)
    G.nodes[ntype].data["inp"] = inp  # tenseur brut : JAMAIS nn.Parameter (§7.4, 1)
    return inp
