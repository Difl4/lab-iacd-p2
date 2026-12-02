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
