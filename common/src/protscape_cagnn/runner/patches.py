"""The ``CAGNN_EXCLUDE_REV`` patch of ``txgnn/TxGNN.py``: runner-side guards.

WHAT THE PATCH DOES (§6.4)
---------------------------
In ``pretrain``, the ``exclude='reverse_types'`` block was present but commented out
in the repository. It is reactivated behind ``CAGNN_EXCLUDE_REV=1`` (the log prints
``[patch] exclusion des aretes inverses: ACTIVE``). Measured: +0.0051 micro AUPRC
(§3.4). Every future run must carry it; the comparison reference is
0.7976 (patch + import path).

WHY THIS MODULE
----------------
Without the variable, the script would run without error and produce results from the
repository "as is", not comparable to the reference. The runner therefore refuses to
start. It never MODIFIES ``TxGNN.py``.

THE PATCH IN ONE FILE: ``patches/txgnn-exclude-rev.patch`` (a single block,
+12 / -3 lines, in ``pretrain``). It applies to CellAwareGNN @ HEAD:
``cd CellAwareGNN && git apply ../ProtScapeBenchmarking/common/patches/txgnn-exclude-rev.patch``.

CORRECTION (13 December): an earlier version of this text flagged a line
``all_att_df.to_pickle(...)`` as "missing from the save". That was wrong: it is
in both files (line 831 before, 840 after, shifted by 9 by the patch)
and in the upstream repository. The patch changes nothing other than the
``pretrain`` block.
"""

from __future__ import annotations

import os

ENV = "CAGNN_EXCLUDE_REV"


def require_exclude_rev() -> None:
    if os.environ.get(ENV) != "1":
        raise SystemExit(f"{ENV}=1 is required (§3.4, §6.4): without it the run would not be comparable to the 0.7976 reference.")


def check_patch_present(repo: str) -> None:
    path = os.path.join(repo, "txgnn", "TxGNN.py")
    with open(path, encoding="utf-8") as fh:
        if ENV not in fh.read():
            raise SystemExit(f"{path} does not contain the {ENV} patch: wrong repository or unpatched file.")
