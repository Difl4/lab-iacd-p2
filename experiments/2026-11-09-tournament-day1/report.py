"""Writes report.html: the staff's tournament day 1 (2026-11-09), the four games replayed from their transcripts.

    python report.py        # reads proj2-transcripts-2026-11-09.zip and proj2-leaderboard-2026-11-09.xlsx (openpyxl)

The transcripts print starts as "col,row heading"; read that way, the replay reproduces every death in the
transcripts (checked below, and by replay.py).
"""

import re
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.gameview import frames, key, page, player  # noqa: E402

US = "the-gummy-bears"
TEAMS = ["the-gummy-bears", "por-definir-ia", "carreta-furacao-ai", "Tronyaty", "expired_licence", "aarv_the_legacy"]
COLOUR = dict(zip(TEAMS, ("us", "them", "k2", "k3", "k4", "k5")))
HEADING = {"N": 0, "E": 1, "S": 2, "W": 3}


def parse(text):
    head = re.search(r"TRON game (\d+) \| seed (\d+) \| (\d+)x\d+", text)
    teams, rows = [], {}
    for m in re.finditer(r"^(\w)/\w\s+(\S+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s+(\d+),(\d+) ([NESW])\s+(.*)$",
                         text, re.M):
        teams.append(m.group(2))
        rank = float(m.group(3))                    # a tie shares the mean place: 5.5
        rows[m.group(2)] = {"rank": int(rank) if rank.is_integer() else rank, "survived": int(m.group(4)), "territory": int(m.group(5)),
                            "avg_ms": float(m.group(6)), "max_ms": float(m.group(7)),
                            "row": int(m.group(11)), "col": int(m.group(10)), "heading": HEADING[m.group(12)],
                            "end": m.group(13).strip()}
    moves, times = {}, {}
    for m in re.finditer(r"^\s*(\d+) (\S+)\s+(forward|left|right)\s+([\d.]+)", text.split("MOVES:")[1], re.M):
        t, team = int(m.group(1)), m.group(2)
        moves.setdefault(t, {})[team] = "FLR"["forward left right".split().index(m.group(3))]
        times.setdefault(team, []).append((t, float(m.group(4))))
    turns = max(moves)
    order = sorted(teams, key=lambda t: TEAMS.index(t) if t in TEAMS else len(TEAMS) + teams.index(t))   # later teams after
    lines = ["".join(moves.get(t, {}).get(team, "-") for team in order) for t in range(1, turns + 1)]
    return {"game": int(head.group(1)), "size": int(head.group(3)), "teams": order, "rows": rows,
            "moves": lines, "times": times}


def seal_turn(g, data):
    """Our first turn sealed off (no living opponent's head next to our region), and that region's size."""
    from tron.standard.fill import isolated, region
    n, me = g["size"], g["teams"].index(US)
    board = np.zeros((n, n), np.uint8)
    for idx, _ in data["base"]:
        board.flat[idx] = 1
    heads = np.array([[x // n, x % n] for x in data["start"]], np.int32)
    alive = np.ones(len(heads), bool)
    for t, step in enumerate(data["steps"], start=1):
        c = step["cells"]
        for who, idx in zip(c[::2], c[1::2]):
            board.flat[idx] = 1
            heads[who] = (idx // n, idx % n)
        for d in step["dead"]:
            alive[d] = False
        if alive[me] and isolated(board, heads, alive, me):
            return t, int(region(board, int(heads[me, 0]), int(heads[me, 1])).sum())
    return None, None


def board_at(data, turn):
    n = data["n"]
    board = np.zeros(n * n, np.uint8)
    heads = list(data["start"])
    for idx, _ in data["base"]:
        board[idx] = 1
    for step in data["steps"][:turn]:
        c = step["cells"]
        for who, idx in zip(c[::2], c[1::2]):
            board[idx] = 1
            heads[who] = idx
    return board.reshape(n, n), heads


def region_of(g, data, turn):
    from tron.standard.fill import region
    board, heads = board_at(data, turn)
    me, n = g["teams"].index(US), data["n"]
    return [int(x) for x in np.flatnonzero(region(board, heads[me] // n, heads[me] % n).ravel())]


def last_head(data, me, turn):
    return board_at(data, turn)[1][me]


def game_section(g):
    from experiments.gameview import moves_from_record
    rows, me = g["rows"], g["teams"].index(US)
    start = (np.array([[rows[t]["row"], rows[t]["col"]] for t in g["teams"]]), np.array([rows[t]["heading"] for t in g["teams"]]))
    data = frames(None, moves_from_record({"moves": g["moves"]}), g["size"], start=start)
    died = {g["teams"][d]: k + 1 for k, st in enumerate(data["steps"]) for d in st["dead"]}
    for team, r in rows.items():                      # the replay must reproduce the transcript's deaths
        if "survived" not in r["end"]:
            assert died.get(team) == r["survived"], (g["game"], team, died.get(team), r["survived"])
    seal, cells = seal_turn(g, data)
    us = rows[US]
    fast = next((t for t, ms in g["times"][US] if ms < 50), None)
    notes = {1: "Início: 6 riders, um por equipa."}
    if seal:
        notes[seal] = (f"Turno {seal}: ficamos isolados numa região de {cells} células; daqui em diante a nossa jogada é o "
                       f"enchimento (~1 ms), não a procura.")
    if "survived" in us["end"]:
        notes[len(g["moves"])] = f"Turno {len(g['moves'])}: ganhamos, último rider vivo."
    else:
        notes[us["survived"]] = f"Turno {us['survived']}: morremos ({us['end'].replace('crashed into', 'contra o rasto de')}); lugar {us['rank']}."
    colours = {i: COLOUR[t] for i, t in enumerate(g["teams"])}
    events = []
    if seal:
        events.append({"turn": seal, "short": "isolados", "area": region_of(g, data, seal), "span": 80,
                       "label": f"ficamos isolados: a nossa região (azul claro) tem {cells} células; daqui em diante só enchemos"})
    if "survived" not in us["end"]:
        events.append({"turn": us["survived"], "short": "morremos", "focus": [last_head(data, me, us["survived"])], "span": 10,
                       "label": f"morremos ({us['end'].replace('crashed into', 'contra o rasto de')}); lugar {us['rank']}"})
    legend = " · ".join(key(COLOUR[t], t) for t in g["teams"])
    table = ("<div class='scroll'><table><tr><th>lugar</th><th>equipa</th><th>sobreviveu</th><th>ms por jogada (média / máx.)</th><th>fim</th></tr>"
             + "".join(f"<tr><td>{rows[t]['rank']}</td><td>{'<b>' + t + '</b>' if t == US else t}</td><td>{rows[t]['survived']}</td>"
                       f"<td>{rows[t]['avg_ms']:.1f} / {rows[t]['max_ms']:.0f}</td><td>{rows[t]['end']}</td></tr>"
                       for t in sorted(g["teams"], key=lambda t: rows[t]["rank"])).replace(".", ",")
             + "</table></div>")
    anim = player(data, colours=colours, notes=notes, events=events, per_tick=max(1, len(g["moves"]) // 300), tick_ms=40,
                  caption=f"Partida {g['game']:02d}, a partida inteira ({len(g['moves'])} turnos). {legend}")
    return (f"<h3>Partida {g['game']:02d}: lugar {us['rank']}</h3>{table}{anim}",
            {"game": g["game"], "rank": us["rank"], "seal": seal, "cells": cells, "fast": fast,
             "after": (us["survived"] - seal) if seal else None, "won": "survived" in us["end"]})


def main():
    with zipfile.ZipFile(HERE / "proj2-transcripts-2026-11-09.zip") as z:
        games = [parse(z.read(n).decode()) for n in sorted(z.namelist()) if n.endswith(".txt")]
    sections, facts = zip(*(game_section(g) for g in games))
    seal_rows = "".join(
        f"<tr><td>{f['game']:02d}</td><td>{f['rank']}</td><td>{f['seal']}</td><td>{f['fast']}</td><td>{f['cells']}</td>"
        f"<td>{'até ao fim (ganhámos)' if f['won'] else f['after']}</td></tr>" for f in facts)
    fill = "; ".join(f"partida {f['game']:02d}: {f['after']} jogadas em {f['cells']} células" for f in facts if not f["won"])
    assert all(f["fast"] == f["seal"] + 1 for f in facts)
    body = f"""
<p class="lead">O 1.º dia do torneio da equipa docente: 4 partidas de 6 riders (uma equipa cada; as outras
equipas ainda não entraram), 128², 1 s por jogada. Ficámos em 1.º (lugar médio 2,00, 2 vitórias), com o MCTS e a
<code>net1</code>. As partidas abaixo são as reais, refeitas a partir das transcrições da equipa docente.</p>

<div class="box"><b>Atenção ao tamanho da amostra.</b> 4 partidas: a <code>por-definir-ia</code> também tem 2
vitórias (lugar médio 2,50). Um jogo diferente mudava a ordem. E o torneio final terá mais riders (17 no nosso
treino); estas partidas confirmam sobretudo que o agente corre no computador do torneio: 0 tempos excedidos, 0
erros, 0 jogadas ilegais.</div>

<h2>1. Porque a média é 445 ms por jogada</h2>
<p>O agente procura ~950 ms por jogada até ficar isolado e depois enche a sua região com o solver (~1 ms por
jogada). Em todas as partidas, a primeira jogada rápida (&lt; 50 ms) é a jogada logo a seguir ao turno em que a
repetição da partida nos dá isolados: a primeira que o agente joga já isolado.</p>
<div class='scroll'><table><tr><th>partida</th><th>lugar</th><th>isolados no turno</th><th>primeira jogada &lt; 50 ms</th>
<th>região (células)</th><th>jogadas depois de isolados</th></tr>{seal_rows}</table></div>
<ul>
<li><b>O enchimento é quase perfeito:</b> onde perdemos, sobrevivemos quase tantas jogadas como células tinha a
região ({fill}).</li>
<li><b>As duas derrotas decidiram-se antes do fecho:</b> ficámos isolados cedo numa região pequena (partidas 01 e
04). É o mesmo padrão que o detetor de erros encontra nas nossas partidas de treino
(<code>experiments/2026-11-08-mistake-finder</code>).</li>
<li>Não há turnos sem limite: as partidas acabam quando resta um rider (até 2 688 turnos), não aos 2 000.</li>
</ul>

<h2>2. As quatro partidas</h2>
<p>As nossas jogadas a dourado. A nota por baixo de cada partida muda nos turnos que importam.</p>
{"".join(sections)}

<h2>3. Reproduzir</h2>
<ul><li><code>proj2-transcripts-2026-11-09.zip</code> e <code>proj2-leaderboard-2026-11-09.xlsx</code>: os ficheiros
da equipa docente. <code>replay.py</code>: confirma que as mortes das transcrições se reproduzem lendo as posições
como "coluna,linha". <code>python report.py</code> regenera esta página (e faz a mesma verificação).</li></ul>
"""
    (HERE / "report.html").write_text(page("Torneio, dia 1 (9 de novembro)", "4 partidas · 6 equipas · gerado por <code>report.py</code>", body))
    print(f"report.html: {(HERE / 'report.html').stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
