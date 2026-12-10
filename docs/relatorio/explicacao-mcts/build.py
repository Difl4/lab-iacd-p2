"""Build mcts.pdf from mcts.md: the <!--FIG:name--> markers become the SVG figures of figs.py.

Needs pandoc and a Chromium (path in CHROME, or the first argument).
python docs/relatorio/explicacao-mcts/build.py /path/to/chrome
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from figs import FIGS  # noqa: E402


def main():
    chrome = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CHROME", "chromium")
    md = (HERE / "mcts.md").read_text()
    md = re.sub(r"<!--FIG:(\w+)-->", lambda m: "\n```{=html}\n" + FIGS[m.group(1)]() + "\n```\n", md)
    with tempfile.TemporaryDirectory() as tmp:
        src, html = Path(tmp) / "mcts.md", Path(tmp) / "mcts.html"
        src.write_text(md)
        subprocess.run(["pandoc", str(src), "-s", "--metadata", "pagetitle=O agente MCTS para o Tron, passo a passo",
                        "-c", str(HERE / "style.css"), "--embed-resources", "-o", str(html)], check=True)
        subprocess.run([chrome, "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={HERE / 'mcts.pdf'}", html.as_uri()], check=True)


if __name__ == "__main__":
    main()
