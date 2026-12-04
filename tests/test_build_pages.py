"""experiments/build_pages.py: every experiment with a README is on the one-page index, a folder without a report
gets a page, and a folder's own report.html (from its report.py) is never overwritten."""
import shutil

import pytest

pytestmark = pytest.mark.skipif(shutil.which("pandoc") is None, reason="needs pandoc")


def _experiments(tmp_path):
    (tmp_path / "README.md").write_text("# Experiências\n\n| pasta |\n|---|\n| [`2026-01-01-a`](2026-01-01-a) |\n")
    a = tmp_path / "2026-01-01-a"
    a.mkdir()
    (a / "README.md").write_text("# Primeira\n\nTexto com [um resultado](results/x.json).\n")
    b = tmp_path / "2026-01-02-b"
    b.mkdir()
    (b / "README.md").write_text("# Segunda\n\n## Resultados\n\nNada.\n")
    (b / "report.html").write_text("<html>o relatório da própria pasta</html>")
    return a, b


def test_every_experiment_is_on_the_index_and_own_reports_are_kept(tmp_path):
    from experiments import build_pages as B
    a, b = _experiments(tmp_path)
    assert B.write_folder_pages(tmp_path) == ["2026-01-01-a"]
    assert B.MARK in (a / "report.html").read_text()
    assert (b / "report.html").read_text() == "<html>o relatório da própria pasta</html>"
    assert B.write_index(tmp_path) == 2
    index = (tmp_path / "index.html").read_text()
    assert "Primeira" in index and "Segunda" in index
    assert 'href="2026-01-01-a/results/x.json"' in index          # a folder's link works from the index
    assert 'href="#2026-01-01-a-top"' in index                    # the index table jumps to the section
    assert 'data-src="2026-01-02-b/report.html"' in index         # the own report opens in place


def test_a_page_written_before_is_rewritten_but_never_an_own_report(tmp_path):
    from experiments import build_pages as B
    a, b = _experiments(tmp_path)
    B.write_folder_pages(tmp_path)
    (a / "README.md").write_text("# Primeira, mudada\n")
    assert B.write_folder_pages(tmp_path) == ["2026-01-01-a"]
    assert "Primeira, mudada" in (a / "report.html").read_text()
    assert "o relatório da própria pasta" in (b / "report.html").read_text()


def test_the_main_line_is_marked_in_order_and_the_rest_is_not(tmp_path, monkeypatch):
    from experiments import build_pages as B
    _experiments(tmp_path)
    monkeypatch.setattr(B, "MAIN_LINE", [("2026-01-02-b", "o que deu"), ("2026-99-99-missing", "não existe")])
    B.write_index(tmp_path)
    index = (tmp_path / "index.html").read_text()
    assert 'class="experiment main" id="2026-01-02-b-top"' in index and "linha principal · 1" in index
    assert 'class="experiment other" id="2026-01-01-a-top"' in index
    assert index.count("<li>") == 1 and "o que deu" in index and "não existe" not in index
