"""Interdit ``nn.Parameter(...)`` dans ``src/`` hors des fichiers listes explicitement.

Reference : docs/00-contexte.md §7.4, point 1, et §9 (« nn.Parameter(...) ne
doit apparaitre nulle part »). ``nn.Parameter(abmil(bags))`` detache le graphe
de calcul sans lever d'erreur et rend l'attention inerte ; la forme fautive est
aussi celle que l'injection gelee exige, donc elle est facile a recopier.

Pourquoi une analyse syntaxique (``ast``) et non un simple grep : les
docstrings de ce depot citent volontairement ``nn.Parameter(abmil(bags))`` pour
expliquer le piege. Un grep les prendrait pour des usages. On cherche des
*appels* : ``nn.Parameter(...)``, ``torch.nn.Parameter(...)`` et un
``Parameter(...)`` importe a nu.

Un fichier ne peut figurer dans ``ALLOWED`` qu'avec une justification ecrite en
face. Au depart la liste est vide : aucun code de ``src/`` n'en a besoin.
"""

import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

# Chemins relatifs a src/, un par ligne, avec la raison. Vide = aucune exception.
ALLOWED = frozenset({
})


def find_parameter_calls(source: str):
    """Numeros de ligne des appels a ``Parameter`` / ``*.Parameter`` dans ``source``."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            f = node.func
            if (isinstance(f, ast.Attribute) and f.attr == "Parameter") or \
               (isinstance(f, ast.Name) and f.id == "Parameter"):
                lines.append(node.lineno)
    return sorted(lines)


def scan(src_root: Path, allowed=ALLOWED):
    """``fichier:ligne`` de chaque appel a Parameter hors des fichiers autorises."""
    offenders = []
    for path in sorted(src_root.rglob("*.py")):
        rel = path.relative_to(src_root).as_posix()
        if rel in allowed:
            continue
        for ln in find_parameter_calls(path.read_text(encoding="utf-8")):
            offenders.append(f"{rel}:{ln}")
    return offenders


class NoDetach(unittest.TestCase):
    def test_src_has_no_parameter_calls_outside_allowlist(self):
        offenders = scan(SRC)
        self.assertEqual(offenders, [], "nn.Parameter( interdit hors liste (§7.4, piege 1) : "
                                        + ", ".join(offenders))

    def test_src_is_actually_scanned(self):
        """Garde contre un passage a vide : le scan doit voir des fichiers de src/."""
        self.assertGreater(len(list(SRC.rglob("*.py"))), 0)

    # --- Le detecteur lui-meme, dans les deux sens.

    def test_detector_finds_the_faulty_forms(self):
        for code in ("import torch.nn as nn\nx = nn.Parameter(abmil(bags))\n",
                     "import torch\nx = torch.nn.Parameter(t)\n",
                     "from torch.nn import Parameter\nx = Parameter(t)\n"):
            self.assertEqual(len(find_parameter_calls(code)), 1, code)

    def test_detector_ignores_docstrings_and_comments(self):
        code = '"""piege : nn.Parameter(abmil(bags))"""\n# nn.Parameter(x)\nx = 1\n'
        self.assertEqual(find_parameter_calls(code), [])

    def test_allowlist_is_honoured_and_offenders_reported(self):
        """Sur un faux src/ : le fichier fautif est signale, le meme fichier liste ne l'est plus."""
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "bad.py").write_text("import torch.nn as nn\nx = nn.Parameter(t)\n")
            (root / "ok.py").write_text("x = 1\n")
            self.assertEqual(scan(root, allowed=frozenset()), ["bad.py:2"])
            self.assertEqual(scan(root, allowed=frozenset({"bad.py"})), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
