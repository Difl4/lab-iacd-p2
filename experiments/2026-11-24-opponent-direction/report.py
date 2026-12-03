"""Writes report.html: what each cheap model of the other riders' moves gains over the search's table
(results/fit_decisions_v*.txt, fit.py's output on decisions.py's stored decisions).

    python report.py        # writes report.html
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.gameview import page  # noqa: E402

R = HERE / "results"
MODELS = [("fit_decisions_v2.txt", "10 factos baratos à volta do rider"),
          ("fit_decisions_v3.txt", "+ a reta que já leva e mais 3 factos")]


def num(x, d=4, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace(".", ",").replace("-", "−")


def read(name):
    t = (R / name).read_text()
    g = re.search(r"model - table: ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", t)
    side = re.search(r"model\s+log-lik.*turn side right ([\d.]+)", t)
    return float(g[1]), float(g[2]), float(g[3]), float(side[1])


def main():
    rows = [(label, *read(f)) for f, label in MODELS]
    W, rowh, L = 620, 40, 260
    x = lambda v: L + (v + 0.01) * (W - L - 30) / 0.05
    H = 50 + rowh * len(rows)
    svg = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="ganho sobre a tabela">']
    for v in (-0.01, 0, 0.01, 0.02, 0.03, 0.04):
        svg.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="20" y2="{H-20}" stroke="var(--line)" stroke-width="{2 if v == 0 else 1}"/>'
                   f'<text x="{x(v):.1f}" y="14" text-anchor="middle" font-size="11">{num(v, 2, True) if v else "0"}</text>')
    for i, (label, m, lo, hi, side) in enumerate(rows):
        yy = 40 + i * rowh
        svg.append(f'<text x="{L-8}" y="{yy+4}" text-anchor="end" font-size="11">{label[:44]}</text>'
                   f'<line x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{yy}" y2="{yy}" stroke="var(--k1)" stroke-width="2"/>'
                   f'<circle cx="{x(m):.1f}" cy="{yy}" r="4.5" fill="var(--k1)"/>'
                   f'<text x="{x(m):.1f}" y="{yy+17}" text-anchor="middle" font-size="10">{num(m, 4, True)} · lado certo {num(side, 3)}</text>')
    svg.append(f'<text x="{L}" y="{H-4}" font-size="11">nats por decisão sobre a tabela (16–24 Nov, 117 917 decisões)</text></svg>')
    body = f"""
<h2>Quanto ganham os modelos baratos à tabela</h2>{''.join(svg)}
<p>Ajustados em 9–13 Nov, avaliados em 16–24 Nov; intervalos de 95% por partida. A tabela divide as viragens ao meio
(lado certo 0,500). Os dez factos à volta do rider não ganham nada; a reta que o rider já leva diz <b>quando</b> vai
virar, e o lado certo só sobe para 0,61. O que decide para onde vai um rider real é a sua própria procura.</p>"""
    meta = "24 de novembro de 2026 · 56 partidas oficiais (9–24 Nov) · repetido a 3 Dez com as decisões guardadas"
    extra = "<style>.chart{max-width:100%;height:auto;margin:8px 0}.chart text:not([fill]){fill:var(--fg)}</style>"
    (HERE / "report.html").write_text(page("Para onde vão os outros riders: um modelo barato", meta, extra + body))
    print("report.html written")


if __name__ == "__main__":
    main()
