"""Writes report.html from results/state.json (es_driver.py's state after run 4): the slope test's p after each round,
the four parameters' path, and every pair's result against the direction it tried.

    python report.py        # writes report.html
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.gameview import page  # noqa: E402

NAMES = ("a₀", "a₁", "log β", "κ×100")
COLS = ("var(--k1)", "var(--k2)", "var(--k3)", "var(--us)")


def num(x, d=2, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace(".", ",").replace("-", "−")


def p_chart(hist):
    W, H, L, B = 520, 240, 50, 40
    x = lambda r: L + 20 + r * (W - L - 50) / 8
    y = lambda v: 16 + (H - B - 16) * (1 - v)
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="p do teste de declive">']
    for v in (0, .25, .5, .75, 1):
        out.append(f'<line x1="{L}" x2="{W-20}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="var(--line)"/>'
                   f'<text x="{L-6}" y="{y(v)+4:.1f}" text-anchor="end" font-size="11">{num(v)}</text>')
    out.append(f'<line x1="{L}" x2="{W-20}" y1="{y(.05):.1f}" y2="{y(.05):.1f}" stroke="var(--them)"/>')
    out.append(f'<text x="{W-24}" y="{y(.05)-4:.1f}" text-anchor="end" font-size="10">p = 0,05</text>')
    pts = []
    for h in hist:
        pts.append(f"{x(h['round']):.1f},{y(h['p']):.1f}")
        out.append(f'<circle cx="{x(h["round"]):.1f}" cy="{y(h["p"]):.1f}" r="4" fill="var(--k1)"/>'
                   f'<text x="{x(h["round"]):.1f}" y="{H-B+16}" text-anchor="middle" font-size="11">{h["round"]}</text>')
    out.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="var(--k1)"/>'
               f'<text x="{(L+W)/2}" y="{H-4}" text-anchor="middle" font-size="11">ronda</text></svg>')
    return "".join(out)


def theta_chart(hist, start=(0.0, 0.0, 1.0, 0.0)):
    W, H, L, B = 520, 260, 50, 40
    path = [start] + [h["theta"] for h in hist]
    x = lambda r: L + 20 + r * (W - L - 130) / 9
    y = lambda v: 16 + (H - B - 16) * (1.4 - v) / 1.8
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="parâmetros por ronda">']
    for v in (-0.4, 0, 0.4, 0.8, 1.2):
        out.append(f'<line x1="{L}" x2="{W-110}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="var(--line)" stroke-width="{2 if v == 0 else 1}"/>'
                   f'<text x="{L-6}" y="{y(v)+4:.1f}" text-anchor="end" font-size="11">{num(v, 1)}</text>')
    for r in range(len(path)):
        out.append(f'<text x="{x(r):.1f}" y="{H-B+16}" text-anchor="middle" font-size="11">{"início" if r == 0 else r - 1}</text>')
    ends, last = {}, -1e9
    for k in sorted(range(4), key=lambda k: y(path[-1][k])):
        last = max(y(path[-1][k]), last + 13)
        ends[k] = last
    for k in range(4):
        pts = " ".join(f"{x(r):.1f},{y(t[k]):.1f}" for r, t in enumerate(path))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{COLS[k]}" stroke-width="2"/>'
                   f'<text x="{x(len(path)-1)+8:.1f}" y="{ends[k]+4:.1f}" font-size="11" fill="{COLS[k]}">{NAMES[k]}</text>')
    out.append(f'<text x="{(L+W-110)/2}" y="{H-4}" text-anchor="middle" font-size="11">depois da ronda</text></svg>')
    return "".join(out)


def pairs_chart(d):
    """Each pair's d, in order: the spread the slope had to be found in."""
    W, H, L, B = 620, 220, 50, 36
    y = lambda v: 16 + (H - B - 16) * (14 - v) / 28
    x = lambda i: L + 10 + i * (W - L - 30) / (len(d) - 1)
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="resultado de cada par">']
    for v in (-14, -7, 0, 7, 14):
        out.append(f'<line x1="{L}" x2="{W-20}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="var(--line)" stroke-width="{2 if v == 0 else 1}"/>'
                   f'<text x="{L-6}" y="{y(v)+4:.1f}" text-anchor="end" font-size="11">{num(v, 0, True) if v else "0"}</text>')
    for i, v in enumerate(d):
        out.append(f'<line x1="{x(i):.1f}" x2="{x(i):.1f}" y1="{y(0):.1f}" y2="{y(v):.1f}" stroke="var(--k1)" stroke-width="3"/>')
    out.append(f'<text x="{(L+W)/2}" y="{H-4}" text-anchor="middle" font-size="11">os {len(d)} pares, por ordem</text></svg>')
    return "".join(out)


def main():
    s = json.loads((HERE / "results" / "state.json").read_text())
    hist, d = s["history"], s["d"]
    rows = "".join(f"<tr><td>{h['round']}</td><td>{len(h['d'])}</td><td>{num(h['wald'])}</td><td>{num(h['p'], 3)}</td>"
                   f"<td>{num(h['mean_place_plus'])}</td><td>{num(h['mean_place_minus'])}</td></tr>" for h in hist)
    sd = (sum((v - sum(d) / len(d)) ** 2 for v in d) / (len(d) - 1)) ** 0.5
    body = f"""
<h2>1. Os pesos importam? O teste de declive, ronda a ronda</h2>{p_chart(hist)}
<p>p da regressão de todos os resultados dos pares nas direções que tentaram (Wald, 4 graus de liberdade). Abaixo da
linha vermelha haveria um efeito detetável; nunca desceu de {num(min(h['p'] for h in hist), 2)}.</p>
<h2>2. Para onde andaram os parâmetros</h2>{theta_chart(hist)}
<p>Final: a₀ {num(s['theta'][0], 3)}, a₁ {num(s['theta'][1], 3)} (α = 0: as células disputadas continuam a não ser
de ninguém), log β {num(s['theta'][2], 3)} (sem efeito com α = 0), κ×100 {num(s['theta'][3], 3)} (desconto de
distância desprezável). Praticamente o ponto de partida, que é a folha do agente submetido.</p>
<h2>3. O ruído em que se procurava o sinal</h2>{pairs_chart(d)}
<p>d = lugar(−) − lugar(+) de cada par: as duas partidas da mesma semente só diferem nos pesos. Desvio-padrão
{num(sd, 1)} lugares em {len(d)} pares.</p>
<table><tr><th>ronda</th><th>pares na ronda</th><th>W</th><th>p</th><th>lugar médio (+)</th><th>lugar médio (−)</th></tr>{rows}</table>"""
    meta = "2–3 de dezembro de 2026 · corrida 4 · campo: <code>2026-12-01-realistic-field</code> com adversários sorteados"
    extra = ("<style>.chart{max-width:100%;height:auto;margin:8px 0}.chart text:not([fill]){fill:var(--fg)}"
             "table{border-collapse:collapse}td,th{padding:3px 8px;text-align:right}</style>")
    (HERE / "report.html").write_text(page("Aprender por jogo quanto vale cada célula", meta, extra + body))
    print("report.html written")


if __name__ == "__main__":
    main()
