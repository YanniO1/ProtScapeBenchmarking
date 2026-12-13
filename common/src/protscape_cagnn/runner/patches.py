"""Le correctif ``CAGNN_EXCLUDE_REV`` de ``txgnn/TxGNN.py`` : garde-fous cote runner.

CE QUE FAIT LE CORRECTIF (§6.4)
-------------------------------
Dans ``pretrain``, le bloc ``exclude='reverse_types'`` etait present mais commente
dans le depot. Il est reactive derriere ``CAGNN_EXCLUDE_REV=1`` (le log imprime
``[patch] exclusion des aretes inverses : ACTIVE``). Mesure : +0,0051 d'AUPRC micro
(§3.4). Tous les runs a venir doivent le porter ; la reference de comparaison est
0,7976 (correctif + chemin d'import).

POURQUOI CE MODULE
------------------
Sans la variable, le script tournerait sans erreur et produirait des resultats du
depot « tel quel », incomparables a la reference. Le runner refuse donc de
demarrer. Il ne MODIFIE jamais ``TxGNN.py``.

LE CORRECTIF EN UN FICHIER : ``patches/txgnn-exclude-rev.patch`` (un seul bloc,
+12 / -3 lignes, dans ``pretrain``). Il s'applique a CellAwareGNN @ HEAD :
``cd CellAwareGNN && git apply ../ProtScapeBenchmarking/common/patches/txgnn-exclude-rev.patch``.

CORRECTION (13 decembre) : une version anterieure de ce texte signalait une ligne
``all_att_df.to_pickle(...)`` « absente de la sauvegarde ». C'etait faux : elle est
dans les deux fichiers (ligne 831 avant, 840 apres, decalee de 9 par le correctif)
et dans le depot amont. Le correctif ne change rien d'autre que le bloc de
``pretrain``.
"""

from __future__ import annotations

import os

ENV = "CAGNN_EXCLUDE_REV"


def require_exclude_rev() -> None:
    if os.environ.get(ENV) != "1":
        raise SystemExit(f"{ENV}=1 est requis (§3.4, §6.4) : sans lui le run ne serait pas comparable a la reference 0,7976.")


def check_patch_present(repo: str) -> None:
    path = os.path.join(repo, "txgnn", "TxGNN.py")
    with open(path, encoding="utf-8") as fh:
        if ENV not in fh.read():
            raise SystemExit(f"{path} ne contient pas le correctif {ENV} : mauvais depot ou fichier non patche.")
