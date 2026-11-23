"""The compiled-code cache follows every source file, and never writes outside its folder.

Numba's own cache checks only the file a function is defined in: a caller in another file kept the
old compiled body of a callee that had changed. And when its folder is not writable, Numba falls
back to __pycache__ and then to the home directory, which the tournament forbids (spec section 5).
Each test runs a fresh interpreter on a small package in a temporary folder, without .pyc files:
Python reuses one when the source keeps its size and its whole-second mtime, as an edit here does.
"""

import os
import platform
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    import numba  # noqa: F401
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False

CALLER = textwrap.dedent("""
    from tron.optimized._jit import njit
    from pkg.callee import f

    @njit
    def g():
        return f()
""")


def callee(value):
    return textwrap.dedent(f"""
        from tron.optimized._jit import njit

        @njit
        def f():
            return {value}
    """)


@unittest.skipUnless(HAVE_NUMBA, "Numba is not installed")
class TestJitCache(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.pkg = self.tmp / "pkg"
        self.pkg.mkdir()
        (self.pkg / "__init__.py").write_text("")
        (self.pkg / "caller.py").write_text(CALLER)
        (self.pkg / "callee.py").write_text(callee(1))
        self.cache = self.tmp / "cache"
        self.home = self.tmp / "home"
        self.home.mkdir()

    def tearDown(self):
        for p in (self.cache, self.pkg):
            if p.exists():
                p.chmod(0o700)

    def run_g(self, tmp=None, cache=None, shipped=None, log=False, python=sys.executable):
        """(g(), whether caching is on); with log, also Numba's cache log: what it loaded and what it saved."""
        tmp = tmp or self.tmp
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(self.home), "PYTHONDONTWRITEBYTECODE": "1",
               "PYTHONPATH": os.pathsep.join((str(ROOT), str(tmp))), "NUMBA_DEBUG_CACHE": "1",
               "TRON_NUMBA_SOURCES": str(tmp / "pkg"), "TRON_NUMBA_CACHE_ROOT": str(cache or self.cache),
               "TRON_NUMBA_SHIPPED_ROOT": str(shipped or tmp / "no_shipped")}
        code = "import tron.optimized._jit as j; from pkg.caller import g; print(g(), j.cache_folder() is not None)"
        out = subprocess.run([python, "-c", code], env=env, capture_output=True, text=True, cwd=tmp)
        self.assertEqual(out.returncode, 0, out.stderr)
        *lines, last = out.stdout.splitlines()
        value, cached = last.split()
        if log:
            return int(value), cached == "True", "\n".join(lines)
        return int(value), cached == "True"

    def cache_files(self, where):
        return sorted(p for p in where.rglob("*.nb[ic]")) if where.exists() else []

    def test_a_callee_edit_reaches_its_caller(self):
        self.assertEqual(self.run_g(), (1, True))
        self.assertGreaterEqual(len(self.cache_files(self.cache)), 2)   # the cache was really used
        (self.pkg / "callee.py").write_text(callee(2))                  # caller.py is untouched
        self.assertEqual(self.run_g(), (2, True))

    def test_an_unwritable_cache_compiles_in_memory_and_writes_nowhere(self):
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            self.skipTest("root ignores folder permissions")
        self.cache.mkdir()
        self.cache.chmod(0o500)
        self.assertEqual(self.run_g(), (1, False))
        self.assertEqual(self.cache_files(self.tmp), [])                # not __pycache__, not $HOME

    def test_a_cache_built_in_one_folder_loads_in_another(self):
        self.assertEqual(self.run_g(), (1, True))
        moved = Path(tempfile.mkdtemp()) / "elsewhere"
        shutil.copytree(self.tmp, moved)
        value, cached, log = self.run_g(tmp=moved, cache=moved / "cache", log=True)
        self.assertEqual((value, cached), (1, True))
        self.assertIn("data loaded", log)                               # g, with f compiled into it
        self.assertNotIn("data saved", log)

    def test_a_shipped_cache_seeds_an_empty_cache_folder(self):
        self.assertEqual(self.run_g(), (1, True))
        shipped = self.tmp / "shipped"
        self.cache.rename(shipped)
        value, cached, log = self.run_g(shipped=shipped, log=True)
        self.assertEqual((value, cached), (1, True))
        self.assertIn("data loaded", log)
        self.assertNotIn("data saved", log)
        self.assertGreaterEqual(len(self.cache_files(self.cache)), 2)   # copied where the next import writes

    def test_a_shipped_cache_is_read_in_place_when_nothing_can_be_written(self):
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            self.skipTest("root ignores folder permissions")
        self.assertEqual(self.run_g(), (1, True))
        shipped = self.tmp / "shipped"
        self.cache.rename(shipped)
        for p in shipped.rglob("caller.g-*"):                           # g is not in the shipped cache: compiles
            p.unlink()
        for p in sorted(shipped.rglob("*"), reverse=True) + [shipped]:
            p.chmod(0o500 if p.is_dir() else 0o400)
        self.cache.mkdir()
        self.cache.chmod(0o500)
        before = self.cache_files(self.tmp)
        value, cached, log = self.run_g(shipped=shipped, log=True)
        self.assertEqual((value, cached), (1, True))
        self.assertNotIn("data saved", log)
        self.assertEqual(self.cache_files(self.tmp), before)            # nothing written, anywhere

    def test_a_copied_cache_loads_under_every_numba_the_tournament_may_have(self):
        """Numba before 0.68 stamps a source file by its mtime, which a fresh clone changes. TRON_NUMBA_PYTHONS lists
        interpreters with those Numbas (os.pathsep; Nix's 0.61.0, 0.63.1, 0.67.0); unset, this interpreter alone."""
        pythons = [p for p in os.environ.get("TRON_NUMBA_PYTHONS", "").split(os.pathsep) if p] or [sys.executable]
        for python in pythons:
            with self.subTest(python=python):
                tmp = Path(tempfile.mkdtemp())
                shutil.copytree(self.pkg, tmp / "pkg")
                self.assertEqual(self.run_g(tmp=tmp, cache=tmp / "cache", python=python), (1, True))
                moved = Path(tempfile.mkdtemp()) / "fresh_clone"
                shutil.copytree(tmp, moved)                             # new mtimes, same content
                for p in (moved / "pkg").rglob("*.py"):
                    os.utime(p, (p.stat().st_atime, p.stat().st_mtime + 100))
                value, cached, log = self.run_g(tmp=moved, cache=moved / "cache", python=python, log=True)
                self.assertEqual((value, cached), (1, True))
                self.assertIn("data loaded", log)
                self.assertNotIn("data saved", log)

    @unittest.skipUnless(platform.machine().lower() in ("x86_64", "amd64"), "x86-64 only")
    def test_the_code_names_one_instruction_set_not_the_host_cpu(self):
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(self.home), "PYTHONPATH": str(ROOT)}
        code = "import tron.optimized._jit, numba; print(numba.config.CPU_NAME, repr(numba.config.CPU_FEATURES))"
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.split(), ["x86-64-v3", "''"])


if __name__ == "__main__":
    unittest.main()
