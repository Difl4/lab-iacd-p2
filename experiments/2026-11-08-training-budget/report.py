"""Writes report.html: how much search must a training move get for its move to be worth imitating?

    python report.py        # reads results/; the example position replays a stored game (TRON_GAMES)

Agreement of two searches at a position = the share of (seed of one, seed of the other) pairs that pick the same move,
averaged over positions.
"""

import itertools
import json
import os
import statistics as st
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.gameview import frames, key, page, player, rider_colours, budgets_of  # noqa: E402

RES = HERE / "results"
LIB = Path(os.environ.get("TRON_GAMES", Path.home() / "lab-iacd-data"))
PHASES = (("abertura (15–17 vivos)", 15, 17), ("meio (10–14)", 10, 14), ("final (5–9)", 5, 9), ("fim (2–4)", 2, 4))


def load(name):
    return [json.loads(line) for line in open(RES / name)]


def agree(a, b):
    return st.mean(x == y for x in a for y in b)


def self_agree(a):
    return st.mean(x == y for x, y in itertools.combinations(a, 2))


def num(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def curve_table():
    rows = load("budget_part0.jsonl") + load("budget_part1.jsonl") + load("budget_part2.jsonl")
    budgets = sorted((k for k in rows[0]["moves"] if k != "50000"), key=int)
    out = ["<div class='scroll'><table><tr><th>fase</th><th>posições</th>" + "".join(f"<th>{int(b):,}</th>".replace(",", " ") for b in budgets)
           + "<th>teto: a referência consigo própria</th></tr>"]
    for name, lo, hi in PHASES + (("todas", 2, 17),):
        g = [r for r in rows if lo <= r["alive"] <= hi]
        if not g:
            continue
        cells = [num(st.mean(agree(r["moves"][b], r["moves"]["50000"]) for r in g)) for b in budgets]
        ceiling = num(st.mean(self_agree(r["moves"]["50000"]) for r in g))
        out.append(f"<tr><td>{name}</td><td>{len(g)}</td>" + "".join(f"<td>{c}</td>" for c in cells) + f"<td>{ceiling}</td></tr>")
    return "".join(out) + "</table></div>", len(rows)


def knee_table():
    rows = load("budget_knee.jsonl")
    budgets = sorted((k for k in rows[0]["moves"] if k != "50000"), key=int)
    vals = [st.mean(agree(r["moves"][b], r["moves"]["50000"]) for r in rows) for b in budgets]
    cells = [num(v) for v in vals]
    top = st.mean(self_agree(r["moves"]["50000"]) for r in rows)
    ceiling = num(top)
    reach = next((b for b, v in zip(budgets, vals) if v >= top), None)
    knee_text = (f"Na abertura, 800 iterações ficam abaixo do teto ({cells[0]} contra {ceiling}); "
                 + (f"{int(reach):,}".replace(",", " ") + f" já o atingem ({cells[budgets.index(reach)]})." if reach else "nenhum orçamento medido o atinge."))
    return ("<div class='scroll'><table><tr>" + "".join(f"<th>{int(b):,}</th>".replace(",", " ") for b in budgets)
            + "<th>teto</th></tr><tr>" + "".join(f"<td>{c}</td>" for c in cells) + f"<td>{ceiling}</td></tr></table></div>"), len(rows), knee_text


def references():
    knee = {(r["seed"], r["turn"], r["rider"]): r for r in load("budget_knee.jsonl")}
    plain = {(r["seed"], r["turn"], r["rider"]): r["moves"]["50000"] for r in load("budget_plain50k.jsonl")}
    comp = {(r["seed"], r["turn"], r["rider"]): r for r in load("budget_compet.jsonl")}
    keys = [k for k in knee if k in plain and k in comp]
    net50 = lambda k: knee[k]["moves"]["50000"]  # noqa: E731
    visits = st.mean(st.mean(v) for v in (comp[k]["root_visits"] for k in keys))
    rows = [("procura com rede, 50 000 iterações (a referência das curvas)", num(st.mean(self_agree(net50(k)) for k in keys)),
             "—", num(st.mean(agree(net50(k), plain[k]) for k in keys)), num(st.mean(agree(net50(k), comp[k]["moves"]) for k in keys))),
            ("procura sem rede, 50 000 iterações", num(st.mean(self_agree(plain[k]) for k in keys)),
             num(st.mean(agree(net50(k), plain[k]) for k in keys)), "—", num(st.mean(agree(plain[k], comp[k]["moves"]) for k in keys))),
            ("o agente do torneio: 8 árvores, 1 s", num(st.mean(self_agree(comp[k]["moves"]) for k in keys)),
             num(st.mean(agree(net50(k), comp[k]["moves"]) for k in keys)), num(st.mean(agree(plain[k], comp[k]["moves"]) for k in keys)), "—")]
    table = ("<div class='scroll'><table><tr><th>referência</th><th>consigo própria</th><th>com a de rede, 50k</th>"
             "<th>com a sem rede, 50k</th><th>com o agente do torneio</th></tr>"
             + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table></div>")
    return table, len(keys), visits


def split_table():
    rows = load("label_splits.jsonl")
    comp = {(r["seed"], r["turn"], r["rider"]): r["moves"] for r in load("budget_compet.jsonl")}
    splits = sorted(rows[0]["moves"], key=lambda s: (int(s.split("x")[0]) * int(s.split("x")[1]), int(s.split("x")[0])))
    out = ["<div class='scroll'><table><tr><th>procura</th><th>iterações</th><th>consigo própria</th><th>com o agente do torneio</th></tr>"]
    for s in splits:
        k, b = s.split("x")
        sa = st.mean(self_agree(r["moves"][s]) for r in rows)
        ca = st.mean(agree(r["moves"][s], comp[(r["seed"], r["turn"], r["rider"])]) for r in rows)
        out.append(f"<tr><td>{k} árvore{'s' if k != '1' else ''} × {b}</td><td>{int(k) * int(b):,}".replace(",", " ")
                   + f"</td><td>{num(sa)}</td><td>{num(ca)}</td></tr>")
    return "".join(out) + "</table></div>"


def example():
    """The knee position where the budgets disagree most, replayed around its turn."""
    knee = load("budget_knee.jsonl")
    comp = {(r["seed"], r["turn"], r["rider"]): r["moves"] for r in load("budget_compet.jsonl")}

    def spread(r):
        return len({m for b, ms in r["moves"].items() for m in ms})
    r = max(knee, key=lambda r: (spread(r), -self_agree(r["moves"]["800"]), -r["seed"]))
    seed, turn, me = r["seed"], r["turn"], r["rider"]
    with np.load(LIB / "gen2_games" / f"seed_{seed}.npz") as d:
        moves = d["moves"]
        budgets = budgets_of(d)
    pt = {"forward": "frente", "left": "esquerda", "right": "direita"}
    said = "; ".join(f"{int(b):,}".replace(",", " ") + ": " + ", ".join(pt[m] for m in r["moves"][b])
                     for b in sorted(r["moves"], key=int))
    said += "; agente do torneio: " + ", ".join(pt[m] for m in comp[(seed, turn, me)])
    from agents.mcts.train.board import replay
    for t, board, heads, heading, alive in replay(seed, moves[:turn + 1], 128):
        if t == turn:
            h = heads[me].copy()
    data = frames(seed, moves, 128, first=turn - 15)
    from tron.encoding import DC, DR, TURN
    for t, board, heads_t, heading_t, alive in replay(seed, moves[:turn + 1], 128):
        if t == turn:
            hd, hg = heads_t.copy(), heading_t.copy()
    def cell_for(name):
        m = ("forward", "left", "right").index(name)
        d = (int(hg[me]) + int(TURN[m])) % 4
        return ((int(hd[me, 0]) + int(DR[d])) % 128) * 128 + (int(hd[me, 1]) + int(DC[d])) % 128
    top = lambda ms: max(set(ms), key=ms.count)  # noqa: E731
    c800, cc = top(r["moves"]["800"]), top(comp[(seed, turn, me)])
    event = {"turn": turn, "short": "a posição medida", "focus": [int(hd[me, 0]) * 128 + int(hd[me, 1])],
             "good": [cell_for(cc)], "bad": [] if c800 == cc else [cell_for(c800)], "span": 20,
             "label": (f"a posição medida: verde = a jogada mais escolhida pelo agente do torneio ({pt[cc]})"
                       + ("" if c800 == cc else f"; vermelho = a mais escolhida com 800 iterações ({pt[c800]})"))}
    played = "FLR"[moves[turn][me]]
    return player(data, crop=((int(h[0]) - 24) % 128, (int(h[1]) - 24) % 128, 48, 48), colours=rider_colours(budgets, {me: "us"}), events=[event], tick_ms=60, per_tick=max(1, (len(moves) - turn) // 300),
                  notes={turn - 15: "A partida real (geração 2, jogada com 800 iterações).",
                         turn: f"Turno {turn}, a posição medida. Cada procura, por semente: {said}. Na partida jogou "
                               f"{ {'F': 'frente', 'L': 'esquerda', 'R': 'direita'}[played] }.",
                         len(moves): f"Turno {len(moves)}: fim da partida."},
                  caption=f"Semente {seed}, rider {me} ({key('us', 'azul')}; os outros cada um na sua cor; nesta partida todos procuram 800 iterações), do turno {turn - 15} ao fim da partida ({len(moves)}), janela de 48×48. "
                          f"A posição em que as procuras mais discordam entre as {len(knee)} medidas: um exemplo do que se "
                          f"mede, não uma prova de qual jogada é melhor.")


def main():
    curve, n_curve = curve_table()
    knee, n_knee, knee_text = knee_table()
    refs, n_refs, visits = references()
    body = f"""
<p class="lead">Nas partidas de treino, cada jogada é procurada com 800 iterações e a rede aprende a imitar a escolha.
No torneio, o agente procura ~1 s em 8 árvores. Quanto da escolha de treino muda com mais procura? Se 800 já escolhe o
mesmo que uma procura muito maior, mais procura no treino não ensina nada; se não, os alvos podem melhorar.</p>

<h2>1. Método</h2>
<ul>
<li><b>Posições:</b> posições disputadas de partidas guardadas do ciclo (o rider procurou ali, não estava isolado,
outra cabeça a 12 casas ou menos), tiradas igualmente das quatro fases do jogo (<code>budget.py --pick</code>).</li>
<li><b>Procura:</b> exatamente como no autojogo (uma árvore, a rede como probabilidades a priori, os adversários
próximos movidos pela rede), com o número de iterações fixo. A referência: 50 000 iterações, 2 sementes (a
concordância dela consigo própria é o teto); cada orçamento: 4 sementes.</li>
<li><b>Concordância:</b> a fração de pares (semente de uma, semente da outra) que escolhem a mesma jogada, média sobre
as posições.</li>
</ul>

<h2>2. A curva, por fase ({n_curve} posições)</h2>
<p>Concordância com a referência de 50 000 iterações:</p>
{curve}
<p>A fase "fim" tem só 7 posições: quase não há posições disputadas com 2–4 riders vivos.</p>

<h2>3. O joelho na abertura ({n_knee} posições)</h2>
{knee}
<p>{knee_text}</p>

<h2>4. Que referência? ({n_refs} posições da abertura)</h2>
<p>As curvas acima comparam com uma procura <i>com a rede</i>: partilham os enviesamentos da rede, por isso concordar
com ela pode ser concordar com o mesmo erro. Duas referências independentes: a procura sem rede (50 000 iterações) e o
agente do torneio tal como joga (8 árvores, 1 s, em média {num(visits, 0)} visitas na raiz, somadas nas 8 árvores).</p>
{refs}
<ul>
<li><b>A procura com rede e a sem rede discordam muito:</b> é a medida do enviesamento da rede nestas posições.</li>
<li>O agente do torneio é a referência que importa: é o que a rede vai guiar ao jogar.</li>
</ul>

<h2>5. Dividir a procura em várias árvores</h2>
<p>A mesma ideia, com o agente do torneio como referência: uma procura de N iterações feita como K árvores
independentes com os votos somados (<code>--caps-trees</code>).</p>
{split_table()}
<ul>
<li><b>Mais procura concorda mais com o agente do torneio</b> (de ~0,90 com 1 600 a 0,946 com 12 800).</li>
<li><b>Mais árvores rasas são mais consistentes mas concordam menos:</b> 8 × 200 é a mais estável e a que menos
concorda com o torneio. Consistência não é qualidade.</li>
<li>Estas medidas dizem que os alvos mudam com a procura, não que uma rede treinada com eles joga melhor. Isso decide-se
em partidas: <code>experiments/2026-11-09-gen3-recipe</code>.</li>
</ul>

<h2>6. Uma posição medida</h2>
{example()}

<h2>7. Reproduzir</h2>
<ul>
<li><code>budget.py</code>: escolher as posições e procurá-las (a curva e, com outros orçamentos, o joelho; com
<code>MCTS_NET=</code> vazio, a referência sem rede); <code>compet.py</code>: o agente do torneio nas mesmas posições;
<code>laptop-078-label-splits.sh</code>: as divisões em árvores, como correu (o script <code>splits.py</code> perdeu-se
numa pasta temporária; o resultado ficou).</li>
<li><code>results/</code>: as jogadas escolhidas em cada posição, orçamento e semente.</li>
</ul>
"""
    (HERE / "report.html").write_text(page("Quanta procura deve ter uma jogada de treino", "net1 · posições de partidas do ciclo · gerado por <code>report.py</code>", body))
    print(f"report.html: {(HERE / 'report.html').stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
