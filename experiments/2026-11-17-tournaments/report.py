"""Writes report.html: the staff's tournament runs of 16 and 17 November (14-15 teams, 4 games each), every game
replayed from its transcript.

    python report.py        # reads proj2-transcripts-2026-11-17.zip (its 2026-11-16/ and 2026-11-17/ folders)
                            # and the two leaderboards (proj2-leaderboard-2026-11-1{6,7}.xlsx, read with the stdlib)

The transcripts now list the starts in their own START section ("x,y heading", x the column); the replay must
reproduce every death in the transcripts (checked below).
"""

import html
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.gameview import frames, moves_from_record, page, player  # noqa: E402

US = "the-gummy-bears"
HEADING = {"N": 0, "E": 1, "S": 2, "W": 3}
ZIP = HERE / "proj2-transcripts-2026-11-17.zip"
DAYS = [("2026-11-16/", "proj2-leaderboard-2026-11-16.xlsx", "16 de novembro", "noite de 15 para 16"),
        ("2026-11-17/", "proj2-leaderboard-2026-11-17.xlsx", "17 de novembro", "noite de 16 para 17")]
HISTORY = [("9 nov", 2.0), ("10 nov", 4.125), ("11 nov", 7.25), ("12 nov", 5.0), ("13 nov", 7.75)]


def parse(text):
    head = re.search(r"TRON game (\d+) \| seed (\d+) \| (\d+)x\d+", text)
    rows = {}
    for m in re.finditer(r"^\w/\w\s+(\S+)\s+([\d.]+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s+(.*)$", text, re.M):
        rows[m.group(1)] = {"rank": float(m.group(2)), "survived": int(m.group(3)), "avg_ms": float(m.group(4)),
                            "max_ms": float(m.group(5)), "end": m.group(8).strip()}
    start = text.split("START:")[1].split("MOVES:")[0]
    teams = []
    for m in re.finditer(r"^\s+(\S+)\s+(\d+),(\d+) ([NESW])\s*$", start, re.M):
        teams.append(m.group(1))
        rows[m.group(1)].update(col=int(m.group(2)), row=int(m.group(3)), heading=HEADING[m.group(4)])
    moves, times = {}, {}
    for m in re.finditer(r"^\s*(\d+) (\S+)\s+(forward|left|right)\s+([\d.]+)", text.split("MOVES:")[1], re.M):
        t, team = int(m.group(1)), m.group(2)
        moves.setdefault(t, {})[team] = "FLR"["forward left right".split().index(m.group(3))]
        times.setdefault(team, []).append((t, float(m.group(4))))
    turns = max(moves)
    lines = ["".join(moves.get(t, {}).get(team, "-") for team in teams) for t in range(1, turns + 1)]
    return {"game": int(head.group(1)), "seed": int(head.group(2)), "size": int(head.group(3)), "teams": teams,
            "rows": rows, "moves": lines, "times": times}


def ranking(path):
    """The leaderboard's Ranking sheet as rows (rank, team, games, avg_rank, wins, avg_survived, avg_ms, max_ms,
    timeouts, errors), and its run id."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        ss = ["".join(t.text or "" for t in si.iter("{%s}t" % ns["m"]))
              for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns)] \
            if "xl/sharedStrings.xml" in z.namelist() else []
        root = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    out = []
    for row in root.iter("{%s}row" % ns["m"]):
        vals = []
        for c in row.findall("m:c", ns):
            v, t = c.find("m:v", ns), c.get("t")
            if v is None:
                vals.append("".join(x.text or "" for x in c.iter("{%s}t" % ns["m"])))
            else:
                vals.append(ss[int(v.text)] if t == "s" else v.text)
        out.append(vals)
    run = out[0][0].split("—")[-1].strip()
    rows = [(int(r[0]), r[1], int(r[2]), float(r[3]), int(r[4]), float(r[5]), float(r[6]), float(r[7]), int(r[8]),
             int(r[9])) for r in out if r and r[0].isdigit()]
    assert rows and any(r[1] == US for r in rows), path
    return run, rows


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
    """Our first sealed turn (no living opponent can reach our region), its size, our region's cells, who closed
    it (the riders whose cell entered on that turn touches our region; we ourselves when only our own does), and how
    many riders were still in the open game then."""
    from tron.standard.fill import isolated, region
    me, n = g["teams"].index(US), data["n"]
    for t, board, heads, alive, moved in boards(data):
        if t and alive[me] and isolated(board, heads, alive, me):
            mask = region(board, int(heads[me, 0]), int(heads[me, 1]))
            near = np.zeros_like(mask)
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                near |= np.roll(np.roll(mask, dr, 0), dc, 1)
            closers = [g["teams"][who] for who, idx in moved if who != me and near.flat[idx]]
            return t, int(mask.sum()), [int(x) for x in np.flatnonzero(mask.ravel())], closers or [US], int(alive.sum())
    return None, None, [], [], None


def last_head(data, me, turn):
    for t, _, heads, _, _ in boards(data):
        if t == turn:
            return int(heads[me, 0] * data["n"] + heads[me, 1])


def pt(x):
    """A number the Portuguese way: up to 2 decimals, comma."""
    return f"{x + 1e-9:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def swatch(colour, label):
    return f'<span class="key" style="background: {colour}"></span>{html.escape(label)}'


def css(name):
    return f"var(--{name})" if name == "us" else name


def colours_for(teams):
    """Ours gold; every other team its own hue (oranges/golds kept for us, blues for the region tint), fixed by name
    so a team keeps its colour on both days."""
    others = sorted(t for t in teams if t != US)
    hues = [h for h in range(0, 360, 12) if not (190 <= h <= 235 or 15 <= h <= 65)]
    step = len(hues) / max(1, len(others))
    out = {t: f"hsl({hues[int(k * step)]}, 62%, {48 if k % 2 else 60}%)" for k, t in enumerate(others)}
    out[US] = "us"
    return out


def game_section(g, colour_of):
    rows, me = g["rows"], g["teams"].index(US)
    start = (np.array([[rows[t]["row"], rows[t]["col"]] for t in g["teams"]]), np.array([rows[t]["heading"] for t in g["teams"]]))
    data = frames(None, moves_from_record({"moves": g["moves"]}), g["size"], start=start)
    died = {g["teams"][d]: k + 1 for k, st in enumerate(data["steps"]) for d in st["dead"]}
    for team, r in rows.items():                      # the replay must reproduce the transcript's deaths
        if "survived" not in r["end"]:
            assert died.get(team) == r["survived"], (g["game"], team, died.get(team), r["survived"])
    turn, cells, area, closers, open_riders = seal(g, data)
    us = rows[US]
    won = "survived" in us["end"]
    end = us["end"].replace("crashed into", "contra o rasto de").replace("self-crash", "contra o próprio rasto") \
        .replace("head-on collision", "choque de frente")
    who = ", ".join("nós próprios" if c == US else c for c in closers)
    notes = {1: f"Início: {len(g['teams'])} riders, um por equipa."}
    events = []
    if turn:
        notes[turn] = (f"Turno {turn}: ficamos isolados numa região de {cells} células (fechou: {who}; ainda "
                       f"{open_riders} riders vivos); daqui em diante enchemos a região, sem procurar.")
        events.append({"turn": turn, "short": "isolados", "area": area, "span": 80,
                       "label": f"isolados: a nossa região (azul claro) tem {cells} células; quem fechou: {who}"})
    if won:
        notes[len(g["moves"])] = f"Turno {len(g['moves'])}: ganhamos, último rider vivo."
    else:
        notes[us["survived"]] = f"Turno {us['survived']}: morremos ({end}); lugar {us['rank']:g}."
        events.append({"turn": us["survived"], "short": "morremos", "bad": [last_head(data, me, us["survived"])],
                       "span": 10, "label": f"morremos ({end}); lugar {us['rank']:g}"})
    colours = {i: colour_of[t] for i, t in enumerate(g["teams"])}
    order = sorted(g["teams"], key=lambda t: rows[t]["rank"])
    legend = " · ".join(swatch(css(colour_of[t]), t) for t in order)
    table = ("<div class='scroll'><table><tr><th>lugar</th><th>equipa</th><th>sobreviveu</th><th>ms por jogada (média / máx.)</th><th>fim</th></tr>"
             + "".join(f"<tr><td>{rows[t]['rank']:g}</td><td>{'<b>' + t + '</b>' if t == US else t}</td><td>{rows[t]['survived']}</td>"
                       f"<td>{rows[t]['avg_ms']:.1f} / {rows[t]['max_ms']:.0f}</td><td>{rows[t]['end']}</td></tr>"
                       for t in order).replace(".", ",")
             + "</table></div>")
    anim = player(data, colours=colours, notes=notes, events=events, per_tick=max(1, len(g["moves"]) // 300), tick_ms=40,
                  caption=f"Partida {g['game']:02d} (semente {g['seed']}), a partida inteira ({len(g['moves'])} turnos). {legend}")
    fact = {"game": g["game"], "rank": us["rank"], "seal": turn, "cells": cells, "who": who, "won": won,
            "after": (us["survived"] - turn) if turn else None, "end": end, "survived": us["survived"],
            "turns": len(g["moves"]), "open": open_riders, "n": len(g["teams"])}
    return f"<h4>Partida {g['game']:02d}: lugar {us['rank']:g} de {len(g['teams'])}</h4>{table}{anim}", fact


def day_section(k, folder, sheet, name, night, games, colour_of):
    run, board = ranking(HERE / sheet)
    us = next(r for r in board if r[1] == US)
    sections, facts = zip(*(game_section(g, colour_of) for g in games))
    lb = ("<div class='scroll'><table><tr><th>lugar</th><th>equipa</th><th>lugar médio</th><th>vitórias</th>"
          "<th>turnos sobrevividos (média)</th><th>ms por jogada (média / máx.)</th><th>tempos excedidos</th></tr>"
          + "".join(f"<tr><td>{r[0]}</td><td>{'<b>' + swatch(css(colour_of[r[1]]), r[1]) + '</b>' if r[1] == US else swatch(css(colour_of[r[1]]), r[1])}</td>"
                    f"<td>{r[3]:.3g}</td><td>{r[4]}</td><td>{r[5]:.0f}</td><td>{r[6]:.0f} / {r[7]:.0f}</td><td>{r[8]}</td></tr>"
                    for r in board).replace(".", ",")
          + "</table></div>")
    seal_rows = "".join(
        f"<tr><td>{f['game']:02d}</td><td>{f['rank']:g}</td><td>{f['seal'] or '—'}</td><td>{f['open'] or '—'}</td>"
        f"<td>{f['cells'] or '—'}</td><td>{f['who'] or '—'}</td>"
        f"<td>{'até ao fim (ganhámos)' if f['won'] else f['after'] if f['seal'] else '—'}</td>"
        f"<td>{f['end']} (turno {f['survived']} de {f['turns']})</td></tr>" for f in facts)
    selves = sum(1 for f in facts if f["who"] == "nós próprios")
    body = f"""
<h2>{k}. {name}</h2>
<p>Jogado na {night} (execução <code>{run}</code>): 4 partidas de {len(board)} riders, uma equipa cada, 128², 1 s por
jogada. Ficámos em <b>{us[0]}.º de {len(board)}</b>: lugar médio {pt(us[3])}, {us[4]} vitória{'s' if us[4] != 1 else ''},
{us[5]:.0f} turnos sobrevividos em média, {us[8]} tempos excedidos e {us[9]} erros (máximo {us[7]:.0f} ms por jogada).</p>
<h3>Classificação</h3>
{lb}
<h3>Como acabaram as nossas partidas</h3>
<p>Para cada partida: quando ficámos isolados (nenhum adversário vivo alcança a nossa região), quantos riders ainda
estavam vivos, o tamanho dessa região, quem a fechou (o rider cuja célula desse turno toca a nossa região), quantas
jogadas sobrevivemos depois, e como morremos.</p>
<div class='scroll'><table><tr><th>partida</th><th>lugar</th><th>isolados no turno</th><th>riders vivos</th>
<th>região (células)</th><th>quem fechou</th><th>jogadas depois de isolados</th><th>fim</th></tr>{seal_rows}</table></div>
<p>Em {selves} das 4 partidas fomos nós que nos isolámos (no turno do isolamento, a única célula nova a tocar a nossa
região era a nossa).</p>
<h3>As quatro partidas</h3>
<p>As nossas jogadas a dourado. A nota por baixo de cada partida muda nos turnos que importam; os botões saltam para eles.</p>
{"".join(sections)}
"""
    return body, us, board, facts


def main():
    with zipfile.ZipFile(ZIP) as z:
        days = [[parse(z.read(n).decode()) for n in sorted(z.namelist()) if n.startswith(d[0]) and n.endswith(".txt")]
                for d in DAYS]
    teams = sorted({t for games in days for g in games for t in g["teams"]})
    colour_of = colours_for(teams)
    parts, summary = [], []
    for k, (d, games) in enumerate(zip(DAYS, days), start=1):
        assert len(games) == 4, (d[0], len(games))
        body, us, board, facts = day_section(k, *d, games, colour_of)
        parts.append(body)
        summary.append((d[2], us, board, facts))
    hist = HISTORY + [(s[0].replace(" de novembro", " nov"), s[1][3]) for s in summary]
    hist_rows = "".join(f"<tr><td>{n}</td><td>{pt(v)}</td></tr>" for n, v in hist).replace(".", ",")
    (a, ua, ba, fa), (b, ub, bb, fb) = summary
    surv = lambda board: {r[1]: r[5] for r in board}   # noqa: E731
    sa, sb = surv(ba), surv(bb)
    risers = sorted((t for t in sb if t in sa and t != US), key=lambda t: sb[t] - sa[t], reverse=True)[:3]
    rise = "; ".join(f"<code>{t}</code> {sa[t]:.0f} → {sb[t]:.0f}" for t in risers)
    seals = [f["seal"] for f in fa + fb if f["seal"]]
    body = f"""
<p class="lead">Os torneios da equipa docente de 16 e 17 de novembro, com as 8 partidas reais refeitas a partir das
transcrições. No dia 16 ficámos em <b>{ua[0]}.º de {len(ba)}</b> (lugar médio {pt(ua[3])}); no dia 17 em
<b>{ub[0]}.º de {len(bb)}</b> (lugar médio {pt(ub[3])}). O mesmo agente nos dois dias.</p>

<div class="box"><b>Atenção ao tamanho da amostra.</b> 4 partidas por dia. Uma partida diferente muda vários lugares
na classificação; a diferença entre os dois dias está dentro do que o acaso explica. Nos dois dias: 0 tempos
excedidos e 0 erros.</div>

<h2>0. O que mudou entre os dois dias</h2>
<ul>
<li><b>Sobrevivemos menos:</b> {ua[5]:.0f} turnos em média no dia 16 (o mais alto de todos), {ub[5]:.0f} no dia 17.</li>
<li><b>Outras equipas melhoraram muito</b> (turnos sobrevividos em média, dia 16 → dia 17): {rise}.</li>
<li><b>Ficamos isolados cedo:</b> em todas as 8 partidas, entre os turnos {min(seals)} e {max(seals)}, com quase
todos os riders ainda vivos, e em {sum(1 for f in fa + fb if f['who'] == 'nós próprios')} das 8 fomos nós que nos
isolámos. A partir daí o lugar depende só do tamanho da nossa região ({min(f['cells'] for f in fa + fb)} a
{max(f['cells'] for f in fa + fb)} células); a partida decide-se no jogo aberto, antes disso.</li>
</ul>
<h3>Lugar médio ao longo das execuções</h3>
<div class='scroll'><table><tr><th>execução</th><th>lugar médio</th></tr>{hist_rows}</table></div>
{"".join(parts)}
<h2>3. Reproduzir</h2>
<ul><li><code>proj2-transcripts-2026-11-17.zip</code> (as pastas <code>2026-11-16/</code> e <code>2026-11-17/</code>) e
<code>proj2-leaderboard-2026-11-16.xlsx</code>, <code>proj2-leaderboard-2026-11-17.xlsx</code>: os ficheiros da equipa
docente. <code>python report.py</code> regenera esta página e confirma que as mortes das transcrições se reproduzem.</li></ul>
"""
    (HERE / "report.html").write_text(page("Torneios de 16 e 17 de novembro",
                                           "8 partidas · 14–15 equipas · gerado por <code>report.py</code>", body))
    print(f"report.html: {(HERE / 'report.html').stat().st_size // 1024} KB")
    for s in summary:
        for f in s[3]:
            print(s[0], f)


if __name__ == "__main__":
    main()
