"""Writes report.html: the staff's tournament day 2 (played 2026-11-09 22:19 to 23:02), 8 teams, the four games
replayed from their transcripts.

    python report.py        # reads proj2-transcripts-2026-11-10.zip (its 2026-11-10/ folder) and the leaderboard (openpyxl)

The zip also holds the first run's games (2026-11-09/), reported in ../2026-11-09-tournament-day1. Starts read as
"col,row heading", as there; the replay must reproduce every death in the transcripts (checked below).
"""

import re
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.gameview import frames, key, moves_from_record, page, player  # noqa: E402

US = "the-gummy-bears"
HEADING = {"N": 0, "E": 1, "S": 2, "W": 3}
DAY = "2026-11-10/"
NAMED = ("them", "ally", "k1", "k2", "k3", "k4", "k5")      # gameview's other named colours, by leaderboard order


def parse(text):
    head = re.search(r"TRON game (\d+) \| seed (\d+) \| (\d+)x\d+", text)
    teams, rows = [], {}
    for m in re.finditer(r"^(\w)/\w\s+(\S+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s+(\d+),(\d+) ([NESW])\s+(.*)$",
                         text, re.M):
        teams.append(m.group(2))
        rows[m.group(2)] = {"rank": float(m.group(3)), "survived": int(m.group(4)), "territory": int(m.group(5)),
                            "avg_ms": float(m.group(6)), "max_ms": float(m.group(7)),
                            "row": int(m.group(11)), "col": int(m.group(10)), "heading": HEADING[m.group(12)],
                            "end": m.group(13).strip()}
    moves, times = {}, {}
    for m in re.finditer(r"^\s*(\d+) (\S+)\s+(forward|left|right)\s+([\d.]+)", text.split("MOVES:")[1], re.M):
        t, team = int(m.group(1)), m.group(2)
        moves.setdefault(t, {})[team] = "FLR"["forward left right".split().index(m.group(3))]
        times.setdefault(team, []).append((t, float(m.group(4))))
    turns = max(moves)
    lines = ["".join(moves.get(t, {}).get(team, "-") for team in teams) for t in range(1, turns + 1)]
    return {"game": int(head.group(1)), "seed": int(head.group(2)), "size": int(head.group(3)), "teams": teams,
            "rows": rows, "moves": lines, "times": times}


def boards(data):
    """Per turn (from 0): the board, the heads and who is alive, rebuilt from the player's data."""
    n = data["n"]
    board = np.zeros((n, n), np.uint8)
    for idx, _ in data["base"]:
        board.flat[idx] = 1
    heads = np.array([[x // n, x % n] for x in data["start"]], np.int32)
    alive = np.ones(len(heads), bool)
    yield 0, board, heads, alive, []
    for t, step in enumerate(data["steps"], start=1):
        c = step["cells"]
        moved = []
        for who, idx in zip(c[::2], c[1::2]):
            board.flat[idx] = 1
            heads[who] = (idx // n, idx % n)
            moved.append((who, idx))
        for d in step["dead"]:
            alive[d] = False
        yield t, board, heads, alive, moved


def seal(g, data):
    """Our first sealed turn (no living opponent can reach our region), its size, our region's cells, and who closed
    it: the riders whose cell entered on that turn touches our region (we ourselves when only our own does)."""
    from tron.standard.fill import isolated, region
    me, n = g["teams"].index(US), data["n"]
    for t, board, heads, alive, moved in boards(data):
        if t and alive[me] and isolated(board, heads, alive, me):
            mask = region(board, int(heads[me, 0]), int(heads[me, 1]))
            near = np.zeros_like(mask)
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                near |= np.roll(np.roll(mask, dr, 0), dc, 1)
            closers = [g["teams"][who] for who, idx in moved if who != me and near.flat[idx]]
            return t, int(mask.sum()), [int(x) for x in np.flatnonzero(mask.ravel())], closers or [US]
    return None, None, [], []


def last_head(data, me, turn):
    for t, _, heads, _, _ in boards(data):
        if t == turn:
            return int(heads[me, 0] * data["n"] + heads[me, 1])


def game_section(g, colour_of):
    rows, me = g["rows"], g["teams"].index(US)
    start = (np.array([[rows[t]["row"], rows[t]["col"]] for t in g["teams"]]), np.array([rows[t]["heading"] for t in g["teams"]]))
    data = frames(None, moves_from_record({"moves": g["moves"]}), g["size"], start=start)
    died = {g["teams"][d]: k + 1 for k, st in enumerate(data["steps"]) for d in st["dead"]}
    for team, r in rows.items():                      # the replay must reproduce the transcript's deaths
        if "survived" not in r["end"]:
            assert died.get(team) == r["survived"], (g["game"], team, died.get(team), r["survived"])
    turn, cells, area, closers = seal(g, data)
    us = rows[US]
    won = "survived" in us["end"]
    end = us["end"].replace("crashed into", "contra o rasto de").replace("self-crash", "contra o próprio rasto ou parede") \
        .replace("head-on collision", "choque de frente")
    who = ", ".join("nós próprios" if c == US else c for c in closers)
    notes = {1: f"Início: {len(g['teams'])} riders, um por equipa."}
    events = []
    if turn:
        notes[turn] = (f"Turno {turn}: ficamos isolados numa região de {cells} células (fechou: {who}); daqui em diante "
                       f"enchemos a região (~1 ms por jogada), sem procurar.")
        events.append({"turn": turn, "short": "isolados", "area": area, "span": 80,
                       "label": f"isolados: a nossa região (azul claro) tem {cells} células; quem fechou: {who}"})
    if won:
        notes[len(g["moves"])] = f"Turno {len(g['moves'])}: ganhamos, último rider vivo."
    else:
        notes[us["survived"]] = f"Turno {us['survived']}: morremos ({end}); lugar {us['rank']:g}."
        events.append({"turn": us["survived"], "short": "morremos", "bad": [last_head(data, me, us["survived"])],
                       "span": 10, "label": f"morremos ({end}); lugar {us['rank']:g}"})
    colours = {i: colour_of[t] for i, t in enumerate(g["teams"])}
    legend = " · ".join(key(colour_of[t], t) for t in sorted(g["teams"], key=lambda t: rows[t]["rank"]))
    table = ("<div class='scroll'><table><tr><th>lugar</th><th>equipa</th><th>sobreviveu</th><th>ms por jogada (média / máx.)</th><th>fim</th></tr>"
             + "".join(f"<tr><td>{rows[t]['rank']:g}</td><td>{'<b>' + t + '</b>' if t == US else t}</td><td>{rows[t]['survived']}</td>"
                       f"<td>{rows[t]['avg_ms']:.1f} / {rows[t]['max_ms']:.0f}</td><td>{rows[t]['end']}</td></tr>"
                       for t in sorted(g["teams"], key=lambda t: rows[t]["rank"])).replace(".", ",")
             + "</table></div>")
    anim = player(data, colours=colours, notes=notes, events=events, per_tick=max(1, len(g["moves"]) // 300), tick_ms=40,
                  caption=f"Partida {g['game']:02d} (semente {g['seed']}), a partida inteira ({len(g['moves'])} turnos). {legend}")
    fact = {"game": g["game"], "rank": us["rank"], "seal": turn, "cells": cells, "who": who, "won": won,
            "after": (us["survived"] - turn) if turn else None, "end": end, "survived": us["survived"],
            "turns": len(g["moves"])}
    return f"<h3>Partida {g['game']:02d}: lugar {us['rank']:g}</h3>{table}{anim}", fact


def leaderboard():
    import openpyxl
    ws = openpyxl.load_workbook(HERE / "proj2-leaderboard-2026-11-10.xlsx", data_only=True)["Ranking"]
    rows = [r for r in ws.iter_rows(values_only=True) if isinstance(r[0], int)]
    return rows


def main():
    with zipfile.ZipFile(HERE / "proj2-transcripts-2026-11-10.zip") as z:
        games = [parse(z.read(n).decode()) for n in sorted(z.namelist()) if n.startswith(DAY) and n.endswith(".txt")]
    board = leaderboard()
    order = [r[1] for r in board]
    others = iter(NAMED)
    colour_of = {t: "us" if t == US else next(others) for t in order}
    sections, facts = zip(*(game_section(g, colour_of) for g in games))
    lb = ("<div class='scroll'><table><tr><th>lugar</th><th>equipa</th><th>lugar médio</th><th>vitórias</th>"
          "<th>turnos sobrevividos (média)</th><th>ms por jogada (média / máx.)</th></tr>"
          + "".join(f"<tr><td>{r[0]}</td><td>{'<b>' + r[1] + '</b>' if r[1] == US else key(colour_of[r[1]], r[1])}</td>"
                    f"<td>{r[3]:.3g}</td><td>{r[4]}</td><td>{r[5]:.0f}</td><td>{r[6]:.0f} / {r[7]:.0f}</td></tr>"
                    for r in board).replace(".", ",")
          + "</table></div>")
    seal_rows = "".join(
        f"<tr><td>{f['game']:02d}</td><td>{f['rank']:g}</td><td>{f['seal'] or '—'}</td><td>{f['cells'] or '—'}</td>"
        f"<td>{f['who'] or '—'}</td><td>{'até ao fim (ganhámos)' if f['won'] else f['after'] if f['seal'] else '—'}</td>"
        f"<td>{f['end']} (turno {f['survived']} de {f['turns']})</td></tr>" for f in facts)
    us = next(r for r in board if r[1] == US)
    body = f"""
<p class="lead">O 2.º dia do torneio da equipa docente, jogado na noite de 9 para 10 de novembro: 4 partidas de
8 riders (uma equipa cada; entraram duas equipas novas), 128², 1 s por jogada. Ficámos em <b>{us[0]}.º de 8</b>
(lugar médio {us[3]:.3g}, 0 vitórias), com o mesmo agente do dia 1 (MCTS e a <code>net1</code>). As partidas
abaixo são as reais, refeitas a partir das transcrições da equipa docente.</p>

<div class="box"><b>Atenção ao tamanho da amostra.</b> 4 partidas. Entre o 2.º e o 6.º lugar a diferença de lugar médio é
de 1,5 lugares; uma partida diferente mudava a ordem. As duas equipas novas ficaram em 1.º e 2.º. Correu sem
falhas: 0 tempos excedidos, 0 erros, 0 jogadas ilegais.</div>

<h2>1. A classificação</h2>
{lb}

<h2>2. Como acabaram as nossas partidas</h2>
<p>Para cada partida: quando ficámos isolados (nenhum adversário vivo alcança a nossa região), o tamanho dessa região,
quem a fechou (o rider cuja célula desse turno toca a nossa região), quantas jogadas sobrevivemos depois, e como
morremos.</p>
<div class='scroll'><table><tr><th>partida</th><th>lugar</th><th>isolados no turno</th><th>região (células)</th>
<th>quem fechou</th><th>jogadas depois de isolados</th><th>fim</th></tr>{seal_rows}</table></div>
<ul>
<li><b>Em {sum(1 for f in facts if f['who'] == 'nós próprios')} das 4 partidas fomos nós que nos isolámos:</b> no
turno em que ficámos sozinhos, a única célula nova a tocar a nossa região era a nossa. Entrámos numa bolsa, ou
fechámos a sua entrada. É o padrão que o detetor de erros encontra nas nossas partidas de treino
(<code>experiments/2026-11-08-mistake-finder</code>: ~4,5 auto-fechos por partida) e o que os rótulos de fuga
(rede N1L) tentam corrigir. Se havia fuga nestas posições não está medido: pede o teste de fuga desse detetor.</li>
<li><b>O enchimento é quase perfeito:</b> {"; ".join(f"partida {f['game']:02d}: {f['after']} jogadas em {f['cells']} células" for f in facts if f['seal'])}.
O que decide a partida é o tamanho da região, não o enchimento.</li>
<li><b>A partida 01 acabou num choque de frente</b> (turno 561): os dois riders entraram na mesma célula e morreram
ambos (lugar 5,5 partilhado com a <code>carreta-furacao-ai</code>).</li>
<li><b>Na partida 02 fomos 2.º:</b> isolados no turno 342 numa região grande (2 827 células), enchemo-la até ao turno
3 163; a <code>Tronyaty</code> durou mais.</li>
</ul>

<h2>3. As quatro partidas</h2>
<p>As nossas jogadas a dourado. A nota por baixo de cada partida muda nos turnos que importam; os botões saltam para eles.</p>
{"".join(sections)}

<h2>4. Reproduzir</h2>
<ul><li><code>proj2-transcripts-2026-11-10.zip</code> (a pasta <code>2026-11-10/</code>; a <code>2026-11-09/</code> são as
partidas do dia 1) e <code>proj2-leaderboard-2026-11-10.xlsx</code>: os ficheiros da equipa docente.
<code>python report.py</code> regenera esta página e confirma que as mortes das transcrições se reproduzem.</li></ul>
"""
    (HERE / "report.html").write_text(page("Torneio, dia 2 (10 de novembro)", "4 partidas · 8 equipas · gerado por <code>report.py</code>", body))
    print(f"report.html: {(HERE / 'report.html').stat().st_size // 1024} KB")
    for f in facts:
        print(f)


if __name__ == "__main__":
    main()
