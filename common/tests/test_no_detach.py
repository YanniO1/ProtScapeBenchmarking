"""Forbids ``nn.Parameter(...)`` in ``src/`` outside the files explicitly listed.

Reference: docs/00-contexte.md §7.4, point 1, and §9 ("nn.Parameter(...) must
appear nowhere"). ``nn.Parameter(abmil(bags))`` detaches the computation
graph without raising an error and makes the attention inert; the faulty form is
also the one frozen injection requires, so it is easy to copy by mistake.

Why a syntactic analysis (``ast``) and not a plain grep: this repository's
docstrings deliberately quote ``nn.Parameter(abmil(bags))`` to
explain the trap. A grep would mistake them for usages. What is sought is
*calls*: ``nn.Parameter(...)``, ``torch.nn.Parameter(...)`` and a bare
imported ``Parameter(...)``.

A file can appear in ``ALLOWED`` only with a written justification next to
it. The list starts empty: no code in ``src/`` needs it.
"""

import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

# Paths relative to src/, one per line, with the reason. Empty = no exception.
ALLOWED = frozenset({
})


def find_parameter_calls(source: str):
    """Line numbers of calls to ``Parameter`` / ``*.Parameter`` in ``source``."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            f = node.func
            if (isinstance(f, ast.Attribute) and f.attr == "Parameter") or \
               (isinstance(f, ast.Name) and f.id == "Parameter"):
                lines.append(node.lineno)
    return sorted(lines)


def scan(src_root: Path, allowed=ALLOWED):
    """``file:line`` of each call to Parameter outside the allowed files."""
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
        """Guard against a pass that checks nothing: the scan must see files of src/."""
        self.assertGreater(len(list(SRC.rglob("*.py"))), 0)

    # --- The detector itself, in both directions.

    def test_detector_finds_the_faulty_forms(self):
        for code in ("import torch.nn as nn\nx = nn.Parameter(abmil(bags))\n",
                     "import torch\nx = torch.nn.Parameter(t)\n",
                     "from torch.nn import Parameter\nx = Parameter(t)\n"):
            self.assertEqual(len(find_parameter_calls(code)), 1, code)

    def test_detector_ignores_docstrings_and_comments(self):
        code = '"""piege : nn.Parameter(abmil(bags))"""\n# nn.Parameter(x)\nx = 1\n'
        self.assertEqual(find_parameter_calls(code), [])

    def test_allowlist_is_honoured_and_offenders_reported(self):
        """On a fake src/: the faulty file is flagged, the same file once listed is not any more."""
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "bad.py").write_text("import torch.nn as nn\nx = nn.Parameter(t)\n")
            (root / "ok.py").write_text("x = 1\n")
            self.assertEqual(scan(root, allowed=frozenset()), ["bad.py:2"])
            self.assertEqual(scan(root, allowed=frozenset({"bad.py"})), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
