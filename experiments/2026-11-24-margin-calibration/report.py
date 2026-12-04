"""Writes report.html: the margin by depth (results/margin_d20.txt, analyse.py's output), each margin version's match
result (results/matches.txt, matches.py) and how often each seat collapsed (results/collapse.txt, collapse.py).

    python report.py        # writes report.html
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.gameview import page  # noqa: E402
from experiments.mapview import MAPVIEW_CSS, MAPVIEW_JS, figure, load  # noqa: E402

R = HERE / "results"
VERSION = {("margin_match", "margin:play"): "fixa, 2 passos", ("mixed_match", "margin:play"): "0,45 por turno",
           ("three_match", "margin:play"): "tabela por fase", ("three_match", "margin:play_slope"): "0,45 por turno",
           ("cp_match", "margin:play"): "tabela por contacto", ("cp_match", "margin:play_phase"): "fase com contacto"}
MATCH = {"margin_match": "1.ª", "mixed_match": "2.ª", "three_match": "3.ª", "cp_match": "4.ª"}


def num(x, d=2, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace(".", ",").replace("-", "−")


def margin_by_depth():
    line = next(l for l in (R / "margin_d20.txt").read_text().splitlines() if l.startswith("all "))
    return [(int(d), float(m), float(lo), float(hi)) for d, m, lo, hi in
            re.findall(r"d(\d+): ([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\]", line)]


def matches():
    out, cur = [], None
    for line in (R / "matches.txt").read_text().splitlines():
        if line.endswith("games"):
            cur = line.split()[0]
        m = re.match(r"\s+agents\.mcts\.(margin:\S+)\s+mean place [\d.]+\s+\S+ ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\] ahead (\d+)/(\d+)", line)
        if m:
            out.append((cur, m[1], float(m[2]), float(m[3]), float(m[4]), int(m[5]), int(m[6])))
    return out


def collapses():
    out, cur = {}, None
    for line in (R / "collapse.txt").read_text().splitlines():
        if line.endswith("games"):
            cur = line.split()[0].strip("./")
        m = re.match(r"\s+mcts\.(\S+)\s+seats\s+(\d+)\s+collapses\s+(\d+)", line)
        if m:
            out[(cur, m[1])] = (int(m[3]), int(m[2]))
    return out


def depth_chart(rows):
    W, H, L, B = 560, 280, 50, 40
    x = lambda d: L + 10 + (d - 1) * (W - L - 30) / 19
    y = lambda v: 16 + (H - B - 16) * (12 - v) / 12
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="margem por profundidade">']
    for v in (0, 3, 6, 9, 12):
        out.append(f'<line x1="{L}" x2="{W-20}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="var(--line)"/>'
                   f'<text x="{L-6}" y="{y(v)+4:.1f}" text-anchor="end" font-size="11">{v}</text>')
    out.append(f'<line x1="{x(1)}" x2="{x(20)}" y1="{y(0.45):.1f}" y2="{y(9):.1f}" stroke="var(--them)" stroke-dasharray="5 4"/>'
               f'<text x="{x(12):.1f}" y="{y(3.4):.1f}" font-size="10" fill="var(--them)">0,45 passos por turno</text>')
    for d, m, lo, hi in rows:
        out.append(f'<line x1="{x(d):.1f}" x2="{x(d):.1f}" y1="{y(lo):.1f}" y2="{y(hi):.1f}" stroke="var(--k1)"/>'
                   f'<circle cx="{x(d):.1f}" cy="{y(m):.1f}" r="3.5" fill="var(--k1)"/>')
        if d in (1, 5, 10, 15, 20):
            out.append(f'<text x="{x(d):.1f}" y="{H-B+16}" text-anchor="middle" font-size="11">{d}</text>')
    out.append(f'<text x="{(L+W)/2}" y="{H-4}" text-anchor="middle" font-size="11">turnos simulados à frente</text>'
               f'<text x="14" y="{(H-B)/2}" font-size="11" transform="rotate(-90 14 {(H-B)/2})" text-anchor="middle">margem (passos)</text></svg>')
    return "".join(out)


def forest(rows):
    W, rowh, L = 600, 30, 200
    H = 46 + rowh * len(rows)
    x = lambda v: L + (v + 4) * (W - L - 20) / 8
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="resultados das partidas">']
    for v in (-4, -2, 0, 2, 4):
        out.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="20" y2="{H-24}" stroke="var(--line)" stroke-width="{2 if v == 0 else 1}"/>'
                   f'<text x="{x(v):.1f}" y="14" text-anchor="middle" font-size="11">{num(v, 0, True) if v else "0"}</text>')
    for i, (match, arm, m, lo, hi, ahead, n) in enumerate(rows):
        yy = 36 + i * rowh
        out.append(f'<text x="{L-8}" y="{yy+4}" text-anchor="end" font-size="11">{MATCH[match]}: {VERSION[(match, arm)]} ({n})</text>'
                   f'<line x1="{x(max(-4, lo)):.1f}" x2="{x(min(4, hi)):.1f}" y1="{yy}" y2="{yy}" stroke="var(--k1)" stroke-width="2"/>'
                   f'<circle cx="{x(m):.1f}" cy="{yy}" r="4.5" fill="var(--k1)"/>')
    out.append(f'<text x="{x(-4):.1f}" y="{H-6}" font-size="10">← o sharp à frente</text>'
               f'<text x="{x(4):.1f}" y="{H-6}" text-anchor="end" font-size="10">a margem à frente →</text></svg>')
    return "".join(out)


LAYERS = [("tab", "onde a tabela põe os adversários (10 turnos, % das linhas)", "var(--k4)", "fill"),
          ("dir", "o mesmo com o modelo de direção", "var(--k2)", "fill"),
          ("real", "onde os adversários reais foram", "var(--them)", "dot"),
          ("over", "células que a tabela nos dá e que um adversário real tomou", "var(--us)", "fill")]


def view_section():
    files = sorted((R).glob("view_*.json"))
    if not files:
        return ""
    figs = []
    for f in files:
        game, turns = load(f.with_suffix(""))
        me = game["subject"]
        place = int(game["ranks"][me])
        cap = (f"Partida oficial {game['source'][:10]} n.º {game['source'][11:13]} ({len(game['names'])} riders), "
               f"o nosso rider a dourado (lugar {place}). Em cada turno, os {game['d']} turnos seguintes jogados "
               f"{game['samples']} vezes com as nossas jogadas reais e os adversários sorteados da tabela ou do modelo "
               f"de direção.")
        figs.append(figure(game, LAYERS, turns, caption=cap))
    return (MAPVIEW_CSS + """
<h2>O que a procura imagina e o que aconteceu, turno a turno</h2>
<p>Uma partida oficial real. Em cada turno: a roxo, as células onde a procura (os adversários sorteados da tabela)
põe os outros riders nos 10 turnos seguintes, mais forte quanto mais linhas passam por lá; a verde-azulado, o mesmo
com o modelo de direção; os pontos vermelhos são onde os adversários <b>foram de facto</b>; a dourado, as células que
a tabela nos dá (em pelo menos metade das linhas) e que no tabuleiro real ficaram de um adversário: o otimismo que a
margem tentava corrigir. Por baixo, as nossas células 10 turnos depois, no real e em média em cada modelo.</p>"""
            + "".join(figs) + MAPVIEW_JS)


def main():
    rows, ms, col = margin_by_depth(), matches(), collapses()
    crow = []
    for match in MATCH:
        cells = [f"{num(100 * c / s, 0)}% ({s})" for key, (c, s) in col.items() if key[0] == match and key[1] == "sharp:play"]
        others = [f"{VERSION[(match, k[1])]}: {num(100 * c / s, 0)}%" for k, (c, s) in col.items() if k[0] == match and k[1].startswith("margin")]
        crow.append(f"<tr><td>{MATCH[match]}</td><td>{''.join(cells)}</td><td>{'; '.join(others)}</td></tr>")
    body = f"""
<h2>1. O viés: quanto ficam para trás os adversários da tabela</h2>{depth_chart(rows)}
<p>Margem, em passos, que faz os tabuleiros com adversários sorteados da tabela darem-nos as células que o tabuleiro
real deu, por turnos simulados à frente (5 416 posições de 52 partidas oficiais; intervalos de 95% por partida). Cresce
quase em linha reta, ~0,45 passos por turno.</p>
<h2>2. As partidas: nenhuma versão ganha ao <code>sharp</code></h2>{forest(ms)}
<p>Lugar do <code>sharp</code> menos lugar da versão, por partida (entre parênteses: partidas), intervalo de 95%.
Nenhum intervalo exclui o zero; as versões medidas com mais cuidado (tabelas por fase e por contacto) ficaram atrás.</p>
<h2>3. Fechar-se: a margem não muda a frequência</h2>
<table><tr><th>partida</th><th><code>sharp</code></th><th>versões da margem</th></tr>{''.join(crow)}</table>
<p>Percentagem de lugares que chegam a ≥ 1,0 partes justas entre os turnos 50 e 125 e perdem ≥ 0,6 até 200–300.</p>"""
    body = body.replace("<h2>2. As partidas", view_section() + "<h2>2. As partidas")
    meta = "24–25 de novembro de 2026 · partidas oficiais de 9–24 Nov · código: <code>margin_agent.patch</code> (sobre <code>b185105</code>)"
    extra = ("<style>.chart{max-width:100%;height:auto;margin:8px 0}.chart text:not([fill]){fill:var(--fg)}"
             "table{border-collapse:collapse}td,th{padding:3px 8px;text-align:right}</style>")
    (HERE / "report.html").write_text(page("A margem: adversários simulados mais fracos do que os reais", meta, extra + body))
    print("report.html written")


if __name__ == "__main__":
    main()
