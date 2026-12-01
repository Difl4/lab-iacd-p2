"""tron.release: the copy's imports reach only the copy, and a copy's compiled code is found by that copy alone."""

from tron import release


def test_imports_of_tron_and_agents_are_rewritten_to_the_copy():
    source = ("import os\nfrom tron.encoding import from_protocol\nimport tron.optimized._jit as J\n"
              "    from agents.mcts import play as P\nfrom tronic import x\nimport agentsx\n# from tron import y\n")
    assert release.rewrite(source) == (
        "import os\nfrom submission.tron.encoding import from_protocol\nimport submission.tron.optimized._jit as J\n"
        "    from submission.agents.mcts import play as P\nfrom tronic import x\nimport agentsx\n# from tron import y\n")


def test_a_file_beside_the_source_folders_is_not_this_copys(monkeypatch, tmp_path):
    """The repository's tron/optimized/_jit claims files under tron/, agents/ and experiments/ only, not those of
    submission/ beside them, which the released copy's own _jit caches in its own folder."""
    from tron.optimized import _jit
    (tmp_path / "tron").mkdir()
    (tmp_path / "submission" / "tron").mkdir(parents=True)
    monkeypatch.setenv("TRON_NUMBA_SOURCES", str(tmp_path / "tron"))
    assert _jit._relative(tmp_path / "tron" / "f.py") == "tron"
    assert _jit._relative(tmp_path / "submission" / "tron" / "f.py") is None


def test_the_trace_ignores_files_opened_by_descriptor(tmp_path):
    """open(fd) (torch opens descriptors at import) is not a file of the repository: the trace notes paths only."""
    import os
    import subprocess
    import sys
    head = release._TRACE.split("module, name =")[0]          # the recording, without playing an agent
    code = head + "fd = os.open(os.devnull, os.O_RDONLY)\nopened(fd).close()\nprint(sorted(read))\n"
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "[]", (r.stdout, r.stderr[-500:])


def test_the_released_agent_imports_nothing_outside_the_copy():
    """play.py, as the tournament imports it, loads tron and agents only through submission/: anything outside the
    copy (a package named in a string, which the release does not rewrite) is the development tree, with no shipped
    compiled code."""
    import subprocess
    import sys
    code = ("import sys; import play; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('tron', 'agents')))")
    r = subprocess.run([sys.executable, "-c", code], cwd=release.ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-1500:]
    assert r.stdout.strip().splitlines()[-1] == "[]", r.stdout[-1500:]
