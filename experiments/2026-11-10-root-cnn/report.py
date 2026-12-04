"""The root CNN's report: the README, then what the CNN thinks about our rider turn by turn in a real official game
(results/view_*, written by map_view.py).

    python experiments/2026-11-10-root-cnn/report.py
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.build_pages import render  # noqa: E402
from experiments.gameview import page  # noqa: E402
from experiments.mapview import MAPVIEW_CSS, MAPVIEW_JS, figure, load  # noqa: E402

LAYERS = [("now", "as nossas células agora (território)", "var(--k1)", "fill"),
          ("f30", "a previsão: a nossa parte de cada célula daqui a 30 turnos", "var(--k2)", "fill"),
          ("lost", "a cabeça de corte: células nossas que espera perder em 30 turnos", "var(--k4)", "fill"),
          ("line", "a linha por onde espera que nos fechem", "var(--k5)", "fill"),
          ("real", "as células que se perderam de facto", "var(--them)", "dot")]


def view_section():
    figs = []
    for f in sorted((HERE / "results").glob("view_*.json")):
        game, turns = load(f.with_suffix(""))
        me = game["subject"]
        figs.append(figure(game, LAYERS, turns, caption=(
            f"Partida oficial {game['source'][:10]} n.º {game['source'][11:13]} ({len(game['names'])} riders), o nosso "
            f"rider a dourado (lugar {int(game['ranks'][me])}); rede {game['model']}.")))
    if not figs:
        return ""
    return (MAPVIEW_CSS + """
<h2>O que a CNN pensa, turno a turno</h2>
<p>Uma partida oficial real. Em cada turno: as nossas células agora, a previsão da CNN para daqui a 30 turnos, as
células que a cabeça de corte espera que percamos e a linha por onde espera que nos fechem; os pontos vermelhos
são as células que se perderam de facto. Dá para ver onde a previsão acerta (os fechos óbvios, tarde) e onde não
(os cortes ainda longe, quando a procura teria de decidir).</p>""" + "".join(figs) + MAPVIEW_JS)


def main():
    frag = render(HERE / "README.md")
    m = re.search(r"<h1[^>]*>(.*?)</h1>", frag, re.S)
    title = re.sub("<[^>]+>", "", m.group(1)).strip()
    frag = frag[:m.start()] + frag[m.end():]
    (HERE / "report.html").write_text(page(title, "<code>experiments/2026-11-10-root-cnn</code>", frag + view_section()))
    print("report.html written")


if __name__ == "__main__":
    main()
