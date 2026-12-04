"""Writes report.html: why a field of our own agents misled us, how the 15 other teams were imitated from the staff
transcripts (move times by distance, agent changes by day, clones), the two calibration rounds, and one whole game of
the calibrated field animated. Reads results/ and one stored field game (games/, from session_field.py).

    python report.py        # writes report.html
"""
import html
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.gameview import frames, key, moves_from_record, page, player  # noqa: E402

R = HERE / "results"
SHORT = {"ihavenomouthbutimustscream": "ihavenomouth", "carreta-furacao-ai": "carreta", "aarv_the_legacy": "aarv",
         "expired_licence": "expired", "overfit_squad": "overfit", "por-definir-ia": "por-definir",
         "the-gummy-bears": "nós", "tron_labs": "tron-labs", "carreta_furacao_ai": "carreta",
         "por_definir_ia": "por-definir"}


def short(t):
    return SHORT.get(t, t)


def num(x, d=2, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace(".", ",").replace("-", "−")


# ---------- parsers ----------

def time_mode():
    rows = {}
    for line in (R / "time_mode.txt").read_text().splitlines()[2:]:
        p = line.split()
        if len(p) < 10 or not p[1].isdigit():
            continue
        rows[p[0]] = dict(ms=[float(x) for x in p[2:6]], agree=[float(x) for x in p[6:10]])
    return rows


def drift():
    lines = (R / "drift.txt").read_text().splitlines()
    days = lines[1].split()[1:]
    out = {}
    for line in lines[2:]:
        name, rest = line[:18].strip(), line[18:]
        cells = re.findall(r"(\d\.\d\d)/\s*(\d+)/\d\.\d\d|(-)", rest)
        out[name] = [None if c[2] else (float(c[0]), int(c[1])) for c in cells]
    return days, out


def calibration(path):
    seats, prof = [], {}
    for line in path.read_text().splitlines():
        m = re.match(r"\s+field_seats:(\S+)\s+n\s+(\d+)\s+place\s+([\d.]+) \+- ([\d.]+)\s*(?:target\s+([\d.]+) \((.*)\))?", line)
        if m:
            seats.append(dict(seat=m[1], n=int(m[2]), place=float(m[3]), ci=float(m[4]),
                              target=float(m[5]) if m[5] else None, stand=m[6].split(", ", 1)[1] if m[6] else "o agente submetido"))
        m = re.match(r"\s+(place|seal_turn|seal_share)\s+([\d.]+) \+- ([\d.]+) \(n (\d+)\)", line)
        if m:
            prof[m[1]] = (float(m[2]), float(m[3]), int(m[4]))
    return seats, prof


def final_places():
    """results/calibration_final.txt (final_places.py): {seat: (place, half-width)} in the final field."""
    out, n = {}, 0
    for line in (R / "calibration_final.txt").read_text().splitlines():
        p = line.split()
        if line.endswith("directories"):
            n = int(p[0])
        elif len(p) == 5 and p[1].isdigit():
            out[p[0].removeprefix("team_")] = (float(p[2]), float(p[3]))
    return out, n


def clones():
    out = []
    for block in (R / "win_chain.log").read_text().split("== ")[1:]:
        team = block.split(" (")[0]
        m = re.search(r"diff ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]; accuracy offsets ([\d.]+) net ([\d.]+); on turns offsets ([\d.]+) net ([\d.]+)", block)
        since = re.search(r"since ([\d-]+)", block)[1]
        if m is None or team == "the-gummy-bears":    # AAA changed agent on 1 Dec: no games to train on
            continue
        out.append(dict(team=team, since=since, gain=float(m[1]), lo=float(m[2]), hi=float(m[3]),
                        acc0=float(m[4]), acc=float(m[5]), turn0=float(m[6]), turn=float(m[7])))
    return out


# ---------- charts ----------

def ms_chart(tm):
    """Median ms per move by distance to the nearest rider, one line per team, log scale."""
    W, H, L, B = 560, 340, 60, 40
    bands = ["0–3", "4–8", "9–16", "17+"]
    y = lambda v: 20 + (H - B - 20) * (1 - (math.log10(max(v, 3)) - math.log10(3)) / (math.log10(3000) - math.log10(3)))
    x = lambda i: L + i * (W - L - 110) / 3
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="tempo por jogada por distância">']
    for v in (3, 10, 30, 100, 300, 1000, 3000):
        out.append(f'<line x1="{L}" x2="{W-110}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="var(--line)"/>'
                   f'<text x="{L-6}" y="{y(v)+4:.1f}" text-anchor="end" font-size="11">{v}</text>')
    for i, b in enumerate(bands):
        out.append(f'<text x="{x(i):.1f}" y="{H-B+18}" text-anchor="middle" font-size="11">{b}</text>')
    out.append(f'<text x="{(L+W-110)/2}" y="{H-4}" text-anchor="middle" font-size="11">distância ao rider mais próximo (células)</text>'
               f'<text x="14" y="{(H-B)/2}" font-size="11" transform="rotate(-90 14 {(H-B)/2})" text-anchor="middle">ms por jogada (mediana)</text>')
    names = sorted(tm, key=lambda t: -tm[t]["ms"][0])
    ends, last = {}, -1e9
    for t in sorted(tm, key=lambda t: y(tm[t]["ms"][3])):
        last = max(y(tm[t]["ms"][3]), last + 11)
        ends[t] = last
    for k, t in enumerate(names):
        col = "var(--us)" if t == "the-gummy-bears" else f"hsl({(k * 47) % 360}, 55%, 45%)"
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(tm[t]["ms"]))
        w = 3 if t == "the-gummy-bears" else 1.6
        out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{w}"/>'
                   f'<text x="{x(3)+6:.1f}" y="{ends[t]+4:.1f}" font-size="10" fill="{col}">{html.escape(short(t))}</text>')
    out.append("</svg>")
    return "".join(out)


def drift_table(days, rows):
    """Team x day: voronoi_greedy agreement as the cell colour, median ms as the number."""
    head = "".join(f"<th>{d[3:]}/{d[:2]}</th>" for d in days)
    body = []
    for t, cells in rows.items():
        tds = []
        for c in cells:
            if c is None:
                tds.append("<td class='na'></td>")
            else:
                a, ms = c
                tds.append(f"<td style='background:color-mix(in srgb, var(--accent) {100 * max(0, a - 0.4) / 0.6:.0f}%, var(--card))' "
                           f"title='concordância {num(a)}, {ms} ms'>{ms}</td>")
        body.append(f"<tr><th>{html.escape(short(t))}</th>{''.join(tds)}</tr>")
    return (f"<div class='wide'><table class='heat'><tr><th>equipa</th>{head}</tr>{''.join(body)}</table></div>")


def calib_chart(r1, r2, fin):
    """Mean place of every seat in each round against the team's real tournament place."""
    teams = [s["seat"] for s in r2]
    by1 = {s["seat"]: s for s in r1}
    W, rowh, L = 620, 22, 170
    H = 40 + rowh * len(teams)
    x = lambda p: L + (p - 1) * (W - L - 20) / 15
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="calibração">']
    for p in range(1, 17, 3):
        out.append(f'<line x1="{x(p):.1f}" x2="{x(p):.1f}" y1="20" y2="{H-14}" stroke="var(--line)"/>'
                   f'<text x="{x(p):.1f}" y="14" text-anchor="middle" font-size="11">{p}</text>')
    order = sorted(teams, key=lambda t: next(s for s in r2 if s["seat"] == t)["target"] or 6.9)
    for i, t in enumerate(order):
        s2 = next(s for s in r2 if s["seat"] == t)
        yy = 34 + i * rowh
        tgt = s2["target"] if s2["target"] else 6.9
        lab = "nós (submetido)" if t == "deployed" else short(t.replace("team_", ""))
        out.append(f'<text x="{L-8}" y="{yy+4}" text-anchor="end" font-size="11">{html.escape(lab)}</text>')
        out.append(f'<line x1="{x(tgt):.1f}" x2="{x(tgt):.1f}" y1="{yy-8}" y2="{yy+8}" stroke="var(--fg)" stroke-width="2"/>')
        f = fin.get(t.replace("team_", ""))
        if f:
            fx = x(f[0])
            out.append(f'<path d="M{fx:.1f},{yy-6} l6,6 l-6,6 l-6,-6 z" fill="none" stroke="var(--k1)" stroke-width="1.5"/>')
        if t in by1:
            out.append(f'<circle cx="{x(by1[t]["place"]):.1f}" cy="{yy}" r="4" fill="none" stroke="var(--them)" stroke-width="1.5"/>')
        lo, hi = s2["place"] - s2["ci"], s2["place"] + s2["ci"]
        out.append(f'<line x1="{x(max(1, lo)):.1f}" x2="{x(min(16, hi)):.1f}" y1="{yy}" y2="{yy}" stroke="var(--us)" stroke-width="1.5"/>'
                   f'<circle cx="{x(s2["place"]):.1f}" cy="{yy}" r="4.5" fill="var(--us)"/>')
    out.append(f'<text x="{L}" y="{H-2}" font-size="11">lugar médio (1 = primeiro)</text></svg>')
    return "".join(out)


def clone_chart(cl):
    W, rowh, L = 560, 22, 120
    H = 40 + rowh * len(cl)
    x = lambda v: L + v * (W - L - 40)
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="clones">']
    for v in (0, .25, .5, .75, 1):
        out.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="20" y2="{H-14}" stroke="var(--line)"/>'
                   f'<text x="{x(v):.1f}" y="14" text-anchor="middle" font-size="11">{num(v)}</text>')
    for i, c in enumerate(sorted(cl, key=lambda c: -c["turn"])):
        yy = 34 + i * rowh
        out.append(f'<text x="{L-8}" y="{yy+4}" text-anchor="end" font-size="11">{html.escape(short(c["team"]))}</text>'
                   f'<rect x="{L}" y="{yy-7}" width="{x(c["turn"])-L:.1f}" height="14" fill="var(--k1)"/>'
                   f'<rect x="{L}" y="{yy-3}" width="{max(1, x(c["turn0"])-L):.1f}" height="6" fill="var(--fg)"/>'
                   f'<text x="{x(c["turn"])+4:.1f}" y="{yy+4}" font-size="10">{num(c["turn"])}</text>')
    out.append(f'<text x="{L}" y="{H-2}" font-size="11">fração das viragens reais acertadas (dias de teste)</text></svg>')
    return "".join(out)


# ---------- the game ----------

def field_game():
    path = HERE / "games" / "field_game.json"
    g = json.loads(path.read_text())
    moves = moves_from_record({"moves": g["moves"][0]})
    data = frames(g["seeds"][0], moves, g["size"])
    deaths = {}
    for t, st in enumerate(data["steps"]):
        for i in st["dead"]:
            deaths[i] = t + 1
    res = g["results"][0]
    for i, r in enumerate(res):                      # the replay must be the game that was played
        if i in deaths:
            assert abs(deaths[i] - r["survived"]) <= 1, (i, deaths[i], r["survived"])
    test = g["session"]["test_seat"]
    colours = {i: f"hsl({(k * 360 // 15) % 360}, 55%, 52%)" for k, i in enumerate(j for j in range(16) if j != test)}
    colours[test] = "us"
    legend = []
    for i, (name, r) in enumerate(zip(g["lineup"], res)):
        lab = "nós (o agente submetido)" if i == test else short(name.split(":")[1].replace("team_", ""))
        col = "var(--us)" if i == test else colours[i]
        legend.append((r["rank"], f'<li><span class="key" style="background:{col}"></span>{html.escape(lab)}: '
                                  f'{num(r["rank"], 1).replace(",0", "")}.º</li>'))
    legend = "<ol class='legend'>" + "".join(x for _, x in sorted(legend)) + "</ol>"
    cap = (f"Semente {g['seeds'][0]}: as 15 equipas imitadas e o nosso agente (dourado), ¼ do orçamento de 1,5 s "
           f"como em todas as partidas destes testes. A partida acaba quando todos estão selados (o resto já não "
           f"muda os lugares). Ficámos em {num(res[test]['rank'], 1).replace(',0', '')}.º.")
    return player(data, colours=colours, per_tick=4, tick_ms=40, caption=cap) + legend


def main():
    tm = time_mode()
    days, dr = drift()
    r1, p1 = calibration(R / "calibration_round1.txt")
    r2, p2 = calibration(R / "calibration_round2.txt")
    fin, nfin = final_places()
    cl = clones()
    body = []
    body.append("""
<h2>1. Porque não servia o campo antigo</h2>
<p>Até 1 de dezembro, cada variante jogava contra cópias dos nossos agentes: o MCTS submetido, as outras variantes em
teste e os minimax da equipa. Na ronda 1 de uma comparação de quatro variantes, o agente submetido acabou em
<b>6,96 ± 0,94</b>; na ronda 2, com variantes novas à volta dele, em <b>8,81 ± 1,23</b>. O agente era o mesmo
(verificado: as mesmas jogadas em 40 de 40 posições). A diferença, ~2,3 erros-padrão, vem de os lugares de uma partida
somarem sempre o mesmo: o que as variantes novas ganhavam, tiravam ao vizinho. Um contraste medido assim diz quem ganha
<i>àquele</i> campo, não ao do torneio — onde não há nenhuma cópia nossa.</p>
<p>O torneio diário também não chega: 8 partidas por dia, com um desvio-padrão do nosso lugar de 4,3, dão ±3,0
lugares de incerteza na média de um dia.</p>""")
    body.append(f"""
<h2>2. Quanto pensa cada equipa, e quando</h2>
<p>Nas transcrições oficiais (21 Nov–1 Dez) cada jogada tem o tempo gasto. Por distância ao rider mais próximo
(as primeiras 300 jogadas, uma em cada três):</p>{ms_chart(tm)}
<p>Três famílias: <b>procura pesada</b> a qualquer distância (MotoGPt, MCP, ihavenomouth, tron-labs, nós);
<b>procura leve que aprofunda perto de alguém</b> (TronAI: 35 ms longe de todos, ~380 ms a menos de 17 células;
overfit: 49 ms colado, 1 000 ms longe); e <b>heurísticas rápidas</b> (Tronyaty, por-definir, expired, PIN, aarv).
Tronyaty e Encurralados coincidem com um <code>voronoi_greedy</code> (ir para onde se ganham mais células de
Voronoi num passo) em 99–100% das jogadas, a qualquer distância. O tempo não decide a força: o MotoGPt, o primeiro,
pensa 0,55 s; a aarv pensa ~10 ms e fica perto de nós.</p>""")
    body.append(f"""
<h2>3. Quando mudaram de agente</h2>
<p>Por equipa e por dia: o número é o tempo mediano por jogada (ms) e a cor a concordância com o
<code>voronoi_greedy</code> (escuro = mais). As mudanças de agente veem-se como saltos.</p>{drift_table(days, dr)}
<p>MotoGPt passa de ~6 ms a 549 ms a 24 Nov; Encurralados torna-se <code>voronoi_greedy</code> a 17 Nov e Tronyaty a
19 Nov; MCP 7 → 751 → ~450 ms; overfit 1 000 ms (23–27) → ~50 ms (30 Nov–1 Dez). Os modelos de cada equipa treinam-se
só nos dias depois da última mudança.</p>""")
    body.append(f"""
<h2>4. Clones: redes que jogam como cada equipa</h2>
<p>Para cada equipa, uma rede pequena que escolhe a jogada sem procurar, treinada nas jogadas reais da equipa desde a
sua última mudança e testada a 1 de dezembro (dia que não viu). O difícil são as viragens: a maioria das jogadas é
seguir em frente, e o "hábito" da equipa (a frequência com que vira) quase nunca acerta uma viragem
(barra fina preta). A rede acerta {num(min(c['turn'] for c in cl))}–{num(max(c['turn'] for c in cl))} das
viragens (barra azul). Falta a AAA, que mudou de agente a 1 de dezembro e não tinha partidas depois da
mudança.</p>{clone_chart(cl)}
<p>Todas ganham ao hábito em log-verosimilhança com o intervalo por partida acima de zero; o PIN quase não
(+0,05). Nas jogadas da fase aberta, onde há mais do que uma jogada razoável, as diferenças são menores
(<code>results/win_chain.log</code>, linhas <code>OPEN MOVES</code>).</p>""")
    t1, t2 = p1["place"], p2["place"]
    body.append(f"""
<h2>5. Calibração: o nosso agente tem de ficar onde fica no torneio</h2>
<p>Cada equipa recebe um imitador (um agente da nossa biblioteca, um clone, ou um híbrido com o melhor imitador de
cada fase do jogo) e um perfil de enchimento medido nas transcrições. O nosso agente submetido joga o lugar em teste.
O campo está calibrado quando cada lugar acaba perto do lugar real da equipa, e o nosso perto dos nossos
6,8–7,0.</p>{calib_chart(r1, r2, fin)}
<p>{key('us', 'ronda 2 (19 partidas, intervalo 95%)')} &nbsp; <span class="key" style="border:1.5px solid var(--them);border-radius:50%"></span>ronda 1 (8 partidas)
&nbsp; <span class="key" style="border:1.5px solid var(--k1);transform:rotate(45deg)"></span>campo final ({nfin} partidas)
&nbsp; <b>|</b> o lugar real da equipa no torneio.</p>
<p><b>Ronda 1</b>: o nosso agente em {num(t1[0])} ± {num(t1[1])} — o campo era fraco demais; e selava com
{num(p1['seal_share'][0])} partes justas de território (no torneio 0,62). <b>Ronda 2</b>, com clones, híbridos e
perfis de enchimento: {num(t2[0])} ± {num(t2[1])}, selagem {num(p2['seal_share'][0])}. Ficaram ainda longe tron-labs,
AAA e TronAI (fortes demais) e aarv e por-definir (fracos demais); a versão usada nos testes mistura o
<code>voronoi_greedy</code> com o clone nesses lugares, com probabilidades medidas.</p>
<p><b>Campo final</b>, medido só depois, nas {nfin} partidas que o agente submetido jogou nele: {num(fin['deployed'][0])} ±
{num(fin['deployed'][1])}. <b>Mais fácil do que o torneio</b> por ~1,0–1,2 lugares: ihavenomouth, tron-labs e TronGame
ficaram fortes demais, aarv, Encurralados, AAA e TronAI ficaram fracos demais. As comparações feitas neste campo são justas entre
si (os mesmos adversários para as duas variantes), mas contra adversários mais fracos do que os reais.</p>""")
    body.append(f"""
<h2>6. Uma partida do campo</h2>{field_game()}
<p>Cada variante joga as mesmas sementes que o agente submetido, no mesmo lugar e contra os mesmos 15 adversários; o
resultado é a diferença de lugar por semente. O desvio-padrão dessa diferença é ~4,9 lugares: ±1,4 com 50 pares,
±1,0 com 100, ~370 pares para ±0,5.</p>""")
    meta = ("1–3 de dezembro de 2026 · transcrições oficiais de 21 Nov a 1 Dez · "
            "o que foi medido neste campo: <code>2026-12-01-exploit</code>, <code>2026-12-02-field-reverification</code>, <code>2026-12-02-cell-weights</code>")
    extra = ("<style>.wide{overflow-x:auto}.heat{border-collapse:collapse;font-size:11px}.heat td,.heat th{padding:2px 4px;"
             "text-align:right;border:1px solid var(--bg)}.heat td.na{background:var(--free)}.chart{max-width:100%;height:auto;"
             "margin:8px 0}.chart text:not([fill]){fill:var(--fg)}.legend{columns:3;font-size:12px;padding-left:18px}</style>")
    out = page("Um campo realista: as outras equipas imitadas", meta, extra + "".join(body))
    (HERE / "report.html").write_text(out)
    print("report.html written;", len(out) // 1024, "KB")


if __name__ == "__main__":
    main()
