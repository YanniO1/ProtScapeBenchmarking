"""Tests ``runner.train.split_lock`` with TWO PROCESSES on /scratch (GPFS), not on a fake folder.

Why: the 5 arms of the same seed share the split folder; without an effective
lock, two array tasks would create it at the same time. A lock no one has
checked actually excludes is worthless.

What this test PROVES: two processes on the same node never hold the lock at the same
time, and a non-blocking access fails while it is held. What it does NOT prove: the
consistency across DIFFERENT nodes (the array's tasks run on distinct compute
nodes). For that, the only support is the filesystem type (GPFS, mounted without
``localflock``, see ``findmnt``); a cross-node test would need a job, not launched.

The test folder is created under $CAGNN_ROOT/ then removed. Skipped if /scratch is absent.
"""

import fcntl
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[3])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path(f"{_CAGNN_ROOT}")

CHILD = r"""
import sys, time
sys.path.insert(0, sys.argv[1])
from protscape_cagnn.runner.train import split_lock
d, tag, hold, log = sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
with split_lock(d, "pregenerated_test", 99):
    t0 = time.time()
    time.sleep(hold)
    t1 = time.time()
    open(log, "a").write(f"{tag} {t0:.6f} {t1:.6f}\n")
"""


@unittest.skipUnless(SCRATCH.is_dir(), "/scratch absent")
class SplitLock(unittest.TestCase):
    def test_two_processes_never_overlap_and_nonblocking_fails_while_held(self):
        d = tempfile.mkdtemp(prefix=".flock_test_", dir=str(SCRATCH))
        try:
            log = os.path.join(d, "log.txt")
            py = sys.executable
            args = lambda tag, hold: [py, "-I", "-c", CHILD, str(ROOT / "src"), d, tag, str(hold), log]  # noqa: E731
            p1 = subprocess.Popen(args("P1", 3.0), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            lock = os.path.join(d, ".split_pregenerated_test_99.lock")
            deadline = time.time() + 60  # let P1 import torch and take the lock
            held = False
            while time.time() < deadline and not held:
                if os.path.exists(lock):
                    with open(lock, "w") as probe:
                        try:
                            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            fcntl.flock(probe, fcntl.LOCK_UN)
                        except BlockingIOError:
                            held = True  # le verrou de P1 exclut bien un acces non bloquant
                if not held:
                    time.sleep(0.05)
            self.assertTrue(held, "the lock was never observed held by P1")
            p2 = subprocess.Popen(args("P2", 0.5), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            for p in (p1, p2):
                _, err = p.communicate(timeout=120)
                self.assertEqual(p.returncode, 0, err.decode()[-500:])
            rows = {l.split()[0]: tuple(map(float, l.split()[1:])) for l in open(log).read().splitlines()}
            (a0, a1), (b0, b1) = rows["P1"], rows["P2"]
            self.assertGreaterEqual(b0, a1 - 1e-3, f"P2 entered the critical section before P1 exited ({rows})")
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
