"""Writes report.html: each re-verified variant's paired result as it accumulated (results/pairs_*.json, pairs.py) and
the taught MLP's learning curve (results/learning_curve.txt).

    python report.py        # writes report.html
"""
import math
import re
import statistics as st
import sys
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.gameview import page  # noqa: E402

R = HERE / "results"
ARMS = [("rw75", "peso do lugar 0,75", "var(--k3)"), ("taught", "MLP ensinada", "var(--k1)"),
        ("life", "folha life", "var(--k2)")]


def tcrit(df):
    """1.96 at every size: the normal interval paired_summ.py reports and the stopping rules used, so the page and
    the README give the same numbers."""
    return 1.96


def num(x, d=2, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace(".", ",").replace("-", "−")


def running(d):
    out = []
    for n in range(5, len(d) + 1):
        m = st.mean(d[:n]); h = tcrit(n - 1) * st.stdev(d[:n]) / math.sqrt(n)
        out.append((n, m, m - h, m + h))
    return out


def running_chart(series):
    W, H, L, B = 620, 300, 50, 40
    nmax = max(len(d) for _, _, _, d in series)
    x = lambda n: L + (n - 1) * (W - L - 20) / (nmax - 1)
    y = lambda v: 16 + (H - B - 16) * (6 - v) / 12
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="resultados emparelhados acumulados">']
    for v in (-6, -4, -2, 0, 2, 4, 6):
        out.append(f'<line x1="{L}" x2="{W-20}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="var(--line)" stroke-width="{2 if v == 0 else 1}"/>'
                   f'<text x="{L-6}" y="{y(v)+4:.1f}" text-anchor="end" font-size="11">{num(v, 0, True) if v else "0"}</text>')
    for n in range(10, nmax + 1, 10):
        out.append(f'<text x="{x(n):.1f}" y="{H-B+16}" text-anchor="middle" font-size="11">{n}</text>')
    for k, (arm, label, col, d) in enumerate(series):
        pts = running(d)
        band = " ".join(f"{x(n):.1f},{y(max(-6, min(6, hi))):.1f}" for n, _, _, hi in pts) + " " + \
               " ".join(f"{x(n):.1f},{y(max(-6, min(6, lo))):.1f}" for n, _, lo, _ in reversed(pts))
        out.append(f'<polygon points="{band}" fill="{col}" opacity="0.12"/>'
                   f'<polyline points="{" ".join(f"{x(n):.1f},{y(m):.1f}" for n, m, _, _ in pts)}" fill="none" stroke="{col}" stroke-width="2"/>'
                   f'<line x1="{W-170}" x2="{W-150}" y1="{24+k*16}" y2="{24+k*16}" stroke="{col}" stroke-width="2"/>'
                   f'<text x="{W-144}" y="{28+k*16}" font-size="10">{label} ({len(d)} pares)</text>')
    out.append(f'<text x="{L+4}" y="{y(5.3):.1f}" font-size="10">variante pior ↑</text>'
               f'<text x="{L+4}" y="{y(-5.6):.1f}" font-size="10">variante melhor ↓</text>'
               f'<text x="{(L+W)/2}" y="{H-4}" text-anchor="middle" font-size="11">pares (ordem das sementes)</text></svg>')
    return "".join(out)


def curve():
    rows = []
    for line in (R / "learning_curve.txt").read_text().split("mean passes")[0].splitlines():
        m = re.match(r"\s+([\d.]+)\s+(\d+)\s+([\d.]+)\s+\(([\d.]+)", line)
        if m:
            rows.append((int(m[2]), float(m[3]), float(m[4])))
    return rows


def curve_chart(rows):
    W, H, L, B = 520, 260, 50, 40
    x = lambda r: L + 10 + r * (W - L - 40) / 600
    y = lambda v: 16 + (H - B - 16) * (0.5 - v) / 0.2
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="curva de aprendizagem">']
    for v in (0.30, 0.35, 0.40, 0.45, 0.50):
        out.append(f'<line x1="{L}" x2="{W-20}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="var(--line)"/>'
                   f'<text x="{L-6}" y="{y(v)+4:.1f}" text-anchor="end" font-size="11">{num(v)}</text>')
    for r, v, sd in rows:
        out.append(f'<text x="{x(r):.1f}" y="{H-B+16}" text-anchor="middle" font-size="11">{r}</text>'
                   f'<line x1="{x(r):.1f}" x2="{x(r):.1f}" y1="{y(v-sd):.1f}" y2="{y(v+sd):.1f}" stroke="var(--k1)"/>'
                   f'<circle cx="{x(r):.1f}" cy="{y(v):.1f}" r="4" fill="var(--k1)"/>')
    out.append(f'<polyline points="{" ".join(f"{x(r):.1f},{y(v):.1f}" for r, v, _ in rows)}" fill="none" stroke="var(--k1)"/>'
               f'<text x="{(L+W)/2}" y="{H-4}" text-anchor="middle" font-size="11">linhas de treino (posições de erros)</text>'
               f'<text x="14" y="{(H-B)/2}" font-size="11" transform="rotate(-90 14 {(H-B)/2})" text-anchor="middle">taxa de fuga</text></svg>')
    return "".join(out)


def main():
    series, rows = [], []
    for arm, label, col in ARMS:
        p = json.loads((R / f"pairs_{arm}.json").read_text())
        d = [r["variant"] - r["sharp"] for r in p]
        series.append((arm, label, col, d))
        m, h = st.mean(d), tcrit(len(d) - 1) * st.stdev(d) / math.sqrt(len(d))
        rows.append(f"<tr><td>{label}</td><td>{len(d)}</td><td><b>{num(m, 2, True)} ± {num(h)}</b></td>"
                    f"<td>{sum(x < 0 for x in d)} / {sum(x > 0 for x in d)} / {sum(x == 0 for x in d)}</td></tr>")
    cr = curve()
    body = f"""
<h2>1. As três variantes contra o agente submetido</h2>
<p>Variante menos <code>sharp</code>, lugar por semente (as mesmas sementes, o mesmo lugar, os mesmos 15
adversários), média acumulada e intervalo de 95%. Negativo = a variante à frente.</p>{running_chart(series)}
<table><tr><th>variante</th><th>pares</th><th>variante − sharp</th><th>melhor / pior / igual</th></tr>{''.join(rows)}</table>
<p>Nenhum intervalo exclui o zero. Na ordem em que as partidas acabaram, a MLP ensinada esteve à frente (−1,2 aos 45
pares) e foi-se aproximando do zero; aqui os pares estão por semente, por isso a curva não passa por esses valores. O
peso do lugar, que tinha ganho no rastreio num campo dos nossos agentes, ficou atrás.</p>
<h2>2. A MLP ensinada: mais posições ensinam mais, nas posições</h2>{curve_chart(cr)}
<p>Taxa de fuga nas 143 posições de teste, por número de posições de treino (média de 5 sementes; as barras são o
desvio-padrão entre sementes). Sobe a direito, sem saturar — mas no campo o ganho não aparece em lugares, e por isso
não se minaram mais posições.</p>"""
    meta = "2 de dezembro de 2026 · campo: <code>2026-12-01-realistic-field</code> · base partilhada: as partidas do <code>sharp</code>"
    extra = ("<style>.chart{max-width:100%;height:auto;margin:8px 0}.chart text:not([fill]){fill:var(--fg)}"
             "table{border-collapse:collapse}td,th{padding:3px 8px;text-align:right}</style>")
    (HERE / "report.html").write_text(page("Três variantes medidas de novo, no campo realista", meta, extra + body))
    print("report.html written")


if __name__ == "__main__":
    main()
