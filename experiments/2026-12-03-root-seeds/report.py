"""The 20 seeds' report: the README, then what each part of the submitted agent sees turn by turn in real official
games (results/view_*, written by agent_view.py).

    python experiments/2026-12-03-root-seeds/report.py
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.build_pages import render  # noqa: E402
from experiments.gameview import page  # noqa: E402
from experiments.mapview import MAPVIEW_CSS, MAPVIEW_JS, figure, load  # noqa: E402

LAYERS = [("win", "a janela 15×15 à volta da cabeça (tudo o que a net1 vê; a 1.ª entrada das MLPs)", "var(--k1)", "fill"),
          ("ext", "o resto do tabuleiro em blocos 4×4 até à distância 64, como as MLPs o leem (mais escuro = mais cheio)",
           "var(--k3)", "fill"),
          ("heads", "as 8 cabeças mais próximas (a 3.ª entrada das MLPs)", "var(--them)", "dot"),
          ("terr", "o território que a folha da procura conta: as células mais perto de nós do que de qualquer outro",
           "var(--k2)", "fill"),
          ("room", "depois de isolado: a região que o solver enche", "var(--k5)", "fill")]
CSS = "<style>figure.mapview .note td.pick{font-weight:700;background:#fff1c2}figure.mapview .muted{color:#777}</style>"


def view_section():
    figs = []
    for f in sorted((HERE / "results").glob("view_*.json")):
        game, turns = load(f.with_suffix(""))
        me = game["subject"]
        figs.append(figure(game, LAYERS, turns, caption=(
            f"Partida oficial {game['source'][:10]} n.º {game['source'][11:13]} ({len(game['names'])} riders), o nosso "
            f"rider a dourado (lugar {game['ranks'][me]:g}).")))
    if not figs:
        return ""
    return (MAPVIEW_CSS + CSS + """
<h2>O que o agente submetido vê, turno a turno</h2>
<p>Partidas oficiais reais: as de 30 Nov jogadas pelo agente de então (a mesma procura, com uma só MLP na raiz), as de
5 Dez pelo agente submetido (a média das 20 sementes na raiz): uma em que ficámos em 2.º e uma em que ficámos em 15.º. Em cada
turno do nosso rider, cada camada é uma peça do agente: a janela 15×15 que a net1 e as MLPs veem, o tabuleiro
distante em blocos (só as MLPs), as 8 cabeças mais próximas, o território que a folha conta e, depois de isolado, a
região que o solver enche. Por baixo, as probabilidades de cada jogada: a net1, a MLP de uma semente, a média das 20
sementes (com o mínimo e o máximo entre elas) e a mistura que a procura usa na raiz; a dourado, a jogada feita.
Onde as sementes discordam (intervalos largos) é onde a média muda a raiz.</p>""" + "".join(figs) + MAPVIEW_JS)


def main():
    frag = render(HERE / "README.md")
    m = re.search(r"<h1[^>]*>(.*?)</h1>", frag, re.S)
    title = re.sub("<[^>]+>", "", m.group(1)).strip()
    frag = frag[:m.start()] + frag[m.end():]
    (HERE / "report.html").write_text(page(title, "<code>experiments/2026-12-03-root-seeds</code>", frag + view_section()))
    print("report.html written")


if __name__ == "__main__":
    main()
