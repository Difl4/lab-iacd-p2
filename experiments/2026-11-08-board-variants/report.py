"""Writes report.html: do denser boards or pre-filled obstacles give more tight situations per unit of search?

    python report.py        # reads results/, and one stored game per board for the animations (TRON_GAMES)

Rates are per million search iterations: a game's cost is the iterations of every searched move in it, measured on
the stored games of each board (COST, from the .npz files' `iterations`).
"""

import glob
import json
import os
import statistics as st
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.gameview import page, training_clip  # noqa: E402

LIB = Path(os.environ.get("TRON_GAMES", Path.home() / "lab-iacd-data"))
BOARDS = [  # (key in the stats, size, folder of stored games, name)
    (128, 128, "variants/size128", "128² vazio (o do torneio)"),
    (96, 96, "variants/size96", "96², vazio"),
    (64, 64, "variants/size64", "64², vazio"),
    ("trails", 128, "obstacles/size128_trails", "128² com rastos reais"),
    ("built_open", 128, "obstacles/size128_built_open", "128², construtores, aberto"),
    ("built_almost", 128, "obstacles/size128_built_almost", "128², construtores, quase fechado"),
    ("built_closed", 128, "obstacles/size128_built_closed", "128², construtores, fechado"),
]


def num(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def cost(folder):
    """Mean iterations per game over the stored games of a board, in millions."""
    its = []
    for f in sorted(glob.glob(str(LIB / folder / "seed_*.npz"))):
        with np.load(f) as d:
            its.append(int(d["iterations"].astype(np.int64).sum()))
    return (st.mean(its) / 1e6, len(its)) if its else (None, 0)


def main():
    stats = [json.loads(line) for f in ("variant_stats_laptop.jsonl", "variant_stats_desktop.jsonl", "obstacle_stats.jsonl")
             for line in open(HERE / "results" / f)]
    rows, base = [], None
    for key_, size, folder, name in BOARDS:
        g = [x for x in stats if (x.get("kind") == key_ if isinstance(key_, str) else ("kind" not in x and x["size"] == key_))]
        c, n_cost = cost(folder)
        per = lambda v: sum(v) / len(g)  # noqa: E731
        r = {"name": name, "games": len(g), "turns": per([x["turns"] for x in g]), "kept": per([x["kept"] for x in g]),
             "c10": per([x["collapse10"][1] for x in g]), "c30": per([x["collapse30"][1] for x in g]),
             "traps": per([sum(s < 50 for s in x["sealed"]) for x in g]), "cost": c, "n_cost": n_cost}
        if c:
            for k in ("kept", "c10", "c30", "traps"):
                r[k + "_m"] = r[k] / c
        rows.append(r)
        base = base or r
    table = ["<div class='scroll'><table><tr><th>tabuleiro</th><th>partidas</th><th>turnos</th><th>milhões de iterações por partida</th>"
             "<th>exemplos de treino por M it.</th><th>colapsos em 10 turnos por M it.</th><th>colapsos em 30 por M it.</th>"
             "<th>armadilhas (&lt; 50 células) por M it.</th></tr>"]
    for r in rows:
        rel = lambda k: f" ({num(r[k + '_m'] / base[k + '_m'], 1)}×)" if r is not base else ""  # noqa: E731
        table.append(f"<tr><td>{r['name']}</td><td>{r['games']}</td><td>{num(r['turns'], 0)}</td><td>{num(r['cost'], 2)}</td>"
                     + "".join(f"<td>{num(r[k + '_m'], 1)}{rel(k)}</td>" for k in ("kept", "c10", "c30", "traps")) + "</tr>")
    table = "".join(table) + "</table></div>"
    by = {r["name"]: r for r in rows}
    x = lambda name, k: num(by[name][k + "_m"] / base[k + "_m"], 1)  # noqa: E731
    kept = [r["kept_m"] for r in rows]
    built = [r for r in rows if "construtores" in r["name"]]
    lo = lambda k: num(min(r[k + "_m"] for r in built) / base[k + "_m"], 1)  # noqa: E731
    hi = lambda k: num(max(r[k + "_m"] for r in built) / base[k + "_m"], 1)  # noqa: E731
    conclusions = f"""<ul>
<li><b>Exemplos de treino: o mesmo em todos</b> ({num(min(kept), 0)}–{num(max(kept), 0)} por M it.). Os tabuleiros
mudam o tipo de posição, não a quantidade.</li>
<li><b>O 64² é a fonte mais forte de situações apertadas:</b> {x("64², vazio", "c10")}× os colapsos em 10 turnos e
{x("64², vazio", "traps")}× as armadilhas do 128², pelo mesmo cálculo. O 96²: {x("96², vazio", "c10")}× e
{x("96², vazio", "traps")}×.</li>
<li><b>Os rastos reais estão ao nível do 96²:</b> {x("128² com rastos reais", "c10")}× os colapsos e
{x("128² com rastos reais", "traps")}× as armadilhas. <b>Os construtores dão menos:</b> {lo("c10")}–{hi("c10")}× os
colapsos e {lo("traps")}–{hi("traps")}× as armadilhas.</li>
<li><b>Amostra pequena nos obstáculos</b> (12 partidas por tipo): as razões são estimativas, sem intervalos.</li>
<li><b>Por medir:</b> se treinar nestas partidas melhora o jogo no 128² vazio. É a segunda pergunta do fatorial da
geração 3 (<code>experiments/2026-11-09-gen3-recipe</code>), com 25% do cálculo em 64² (40%), construtores quase fechado
(20%: passagens para fechar), rastos reais (20%) e 96² (20%).</li>
<li><b>O construtor "fechado" nem sempre fecha:</b> em 5 das 12 partidas medidas os 17 riders começam na mesma região.</li>
</ul>"""
    clips = "".join(training_clip(sorted(glob.glob(str(LIB / folder / "seed_*.npz")))[0], size, f"<b>{name}.</b>")
                    for _, size, folder, name in BOARDS if glob.glob(str(LIB / folder / "seed_*.npz")))
    body = f"""
<p class="lead">A rede aprende pouco com situações apertadas (fechos, armadilhas, lutas por uma passagem) porque num
128² vazio com 17 riders elas são raras. Pergunta: que tabuleiros produzem mais dessas situações <b>pelo mesmo
cálculo</b>? Os tabuleiros alternativos só servem para gerar partidas de treino; o agente é sempre julgado no 128²
vazio.</p>

<h2>1. O que se mediu</h2>
<ul>
<li>Partidas de treino normais (17 riders, a <code>net2</code> a 800 iterações, 8 riders fracos com 25–400), em cada
tabuleiro: 3 tamanhos vazios e 4 tipos de obstáculos no 128². Os obstáculos são células já ocupadas no turno 0, como
rastos: as regras, o toro e a entrada da rede não mudam.</li>
<li><b>Construtores:</b> antes da partida, riders baratos conduzem durante um tempo e os seus rastos ficam como
paredes; aberto, quase fechado ou fechado consoante o tempo de construção. Um tabuleiro novo em cada semente.</li>
<li><b>Rastos reais:</b> os rastos de uma partida guardada da geração 2, a 15–50% da duração, deslocados ou rodados,
com espaço livre à volta de cada partida.</li>
<li><b>Colapso:</b> num rider vivo, verificado de 10 em 10 turnos: daqui a 10 (ou 30) turnos tem no máximo metade
das células de Voronoi que tem agora, ou morreu. <b>Armadilha:</b> fechado numa região de menos de 50 células.</li>
<li>As taxas são por milhão de iterações de procura (M it.), o custo real de gerar as partidas; entre parênteses, a
razão para o 128² vazio.</li>
</ul>

<h2>2. Resultados</h2>
{table}
{conclusions}

<h2>3. Uma partida inteira de cada tabuleiro</h2>
{clips}

<h2>4. Reproduzir</h2>
<ul>
<li>Partidas: <code>agents/mcts/train/generate.py --size 64</code> (tamanhos) e <code>--obstacles built:open|almost|closed</code>
/ <code>--obstacles trails --obstacle-games PASTA</code> (obstáculos, <code>agents/mcts/train/obstacles.py</code>);
<code>desktop_share.sh</code> e <code>laptop-obstacle_games.sh</code> como correram.</li>
<li><code>variant_stats.py</code>: o resumo por partida (<code>results/*.jsonl</code>); usa a contagem de Voronoi de
<code>leafbench.py</code>. <code>collapse.py</code>, <code>collapse2.py</code>: a mesma contagem de colapsos noutros
conjuntos de partidas.</li>
<li><code>python report.py</code> regenera esta página (custos e animações: <code>TRON_GAMES=pasta</code> com as
partidas guardadas).</li>
</ul>
"""
    (HERE / "report.html").write_text(page("Tabuleiros para gerar situações apertadas", "17 riders · net2 · gerado por <code>report.py</code>", body))
    print(f"report.html: {(HERE / 'report.html').stat().st_size // 1024} KB")
    for r in rows:
        print(r["name"], r["games"], r.get("cost"), {k: round(r.get(k + "_m", 0), 2) for k in ("kept", "c10", "c30", "traps")})


if __name__ == "__main__":
    main()
