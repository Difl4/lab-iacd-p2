"""SVG figures for mcts.md. Numbers are those quoted in the document (experiments' READMEs)."""
from html import escape

INK, INK2, GRID, BLUE, GREY, ORANGE = "#191919", "#666666", "#e3e3e3", "#257de0", "#9a9a9a", "#f47230"
FONT = 'font-family="Helvetica Neue, Helvetica, Arial, sans-serif"'


def text(x, y, s, size=11, fill=INK, anchor="start", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" {FONT} font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(s)}</text>')


def svg(w, h, body, title):
    return (f'<figure><svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" '
            f'aria-label="{escape(title)}">{body}</svg></figure>')


def forest():
    # (label, delta, lo, hi, entered, pairs/games) — Δ lugar, negative = better
    rows = [
        ("Tabela P(em frente) em vez da rede (12 nov)", -1.13, -1.64, -0.61, True, "201"),
        ("MLP na raiz (k = 1) contra só a net1 (21 nov)", -0.84, -1.66, -0.02, True, "72"),
        ("k de 1,5 a 0,5 contra k fixo (21 nov)", -0.84, -1.42, -0.26, True, "130"),
        ("Média de 20 MLPs na raiz (4 dez)", -0.89, -1.61, -0.17, True, "163"),
        ("Uma árvore partilhada pelos 8 núcleos (22 nov)", -0.10, -0.99, 0.80, True, "9"),
        ("Reaproveitar a árvore entre jogadas", 0.97, -0.28, 2.27, False, "48"),
        ("Folha life, 6 riders (10 nov)", -0.01, -0.42, 0.41, False, "48"),
        ("Valor das folhas aprendido, execução 1", -0.15, -1.15, 0.85, False, "24"),
        ("Valor das folhas aprendido, execução 2", 1.81, 0.17, 3.44, False, "24"),
        ("Contagem por adversário contra tabela", -0.01, -1.33, 1.30, False, "50"),
        ("AlphaZero contra o MCTS, 64×64", 0.71, 0.28, 1.09, False, "40"),
        ("Aluno nas folhas (20 nov)", 1.42, 0.71, 2.12, False, "72"),
        ("Folha life (17 nov)", -0.13, -0.93, 0.70, False, "—"),
        ("Adversário mais próximo hostil", 0.50, -0.30, 1.33, False, "—"),
        ("Rollout de 8 passos", 1.59, 0.89, 2.31, False, "—"),
        ("Margem na folha (25 nov)", -0.47, -1.22, 0.28, False, "48"),
        ("Simular quem joga como voronoi_greedy (2 dez)", 0.92, -0.30, 2.14, False, "58"),
        ("Peso do lugar 0,75 na folha (campo realista)", 0.59, -1.07, 2.25, False, "41"),
        ("MLP ensinada nos erros (campo realista)", -0.33, -1.54, 0.88, False, "68"),
        ("Rede destilada das 20 abaixo da raiz", 0.34, -0.98, 1.66, False, "50"),
    ]
    W, left, right, top, rh = 760, 300, 700, 46, 22
    H = top + rh * len(rows) + 46
    lo_v, hi_v = -2.0, 3.5
    X = lambda v: left + (v - lo_v) / (hi_v - lo_v) * (right - left)
    b = [text(10, 16, "Δ lugar contra a referência de então, com IC 95% (negativo = a variante acabou melhor)", 12, INK, weight="bold")]
    for t in range(-2, 4):
        x = X(t)
        b.append(f'<line x1="{x}" y1="{top-8}" x2="{x}" y2="{H-40}" stroke="{GRID}" stroke-width="1"/>')
        b.append(text(x, H - 26, f"{t:+d}".replace("+0", "0").replace("-", "−"), 10, INK2, "middle"))
    b.append(f'<line x1="{X(0)}" y1="{top-8}" x2="{X(0)}" y2="{H-40}" stroke="{INK2}" stroke-width="1.2"/>')
    b.append(text(X(-1.0), top - 14, "← melhor", 10, INK2, "middle"))
    b.append(text(X(2.0), top - 14, "pior →", 10, INK2, "middle"))
    b.append(text(728, top - 14, "n", 10, INK2, "middle"))
    for i, (lab, d, lo, hi, ent, n) in enumerate(rows):
        y = top + i * rh + 6
        if i == 5:
            b.append(f'<line x1="10" y1="{y-11}" x2="{W-10}" y2="{y-11}" stroke="{GRID}" stroke-width="1"/>')
        c = BLUE if ent else GREY
        b.append(text(292, y + 4, lab, 10.5, INK, "end"))
        b.append(f'<line x1="{X(lo):.1f}" y1="{y}" x2="{X(hi):.1f}" y2="{y}" stroke="{c}" stroke-width="2.5" stroke-linecap="round"/>')
        b.append(f'<circle cx="{X(d):.1f}" cy="{y}" r="5" fill="{c}" stroke="#fff" stroke-width="2"/>')
        b.append(text(728, y + 4, n, 10, INK2, "middle"))
    ly = H - 10
    b.append(f'<circle cx="310" cy="{ly-4}" r="5" fill="{BLUE}"/>' + text(320, ly, "entrou no agente submetido", 10.5))
    b.append(f'<circle cx="500" cy="{ly-4}" r="5" fill="{GREY}"/>' + text(510, ly, "não entrou", 10.5))
    return svg(W, H, "".join(b), "Todas as experiências de MCTS decididas em partidas")


def bars(title, items, vmax, fmt, unit="", width=760, label_w=300, highlight=None, note=None):
    rh, top = 26, 34
    H = top + rh * len(items) + (34 if note else 12)
    X = lambda v: label_w + v / vmax * (width - label_w - 70)
    b = [text(10, 18, title, 12, INK, weight="bold")]
    for i, (lab, v) in enumerate(items):
        y = top + i * rh
        c = BLUE if (highlight is None or i in highlight) else GREY
        b.append(text(label_w - 8, y + 13, lab, 10.5, INK, "end"))
        b.append(f'<rect x="{label_w}" y="{y+2}" width="{X(v)-label_w:.1f}" height="16" rx="4" fill="{c}"/>')
        b.append(text(X(v) + 6, y + 14, fmt(v) + unit, 10.5, INK))
    if note:
        b.append(text(10, H - 10, note, 10, INK2))
    return svg(width, H, "".join(b), title)


def line(title, xs, ys, xlab, ylab, ymin, ymax, xticks, yticks, yfmt, annotate=True):
    W, H, l, r, t, bt = 760, 230, 70, 730, 40, 190
    X = lambda v: l + (v - xs[0]) / (xs[-1] - xs[0]) * (r - l) if not callable(xticks) else xticks(v)
    Y = lambda v: bt - (v - ymin) / (ymax - ymin) * (bt - t)
    b = [text(10, 18, title, 12, INK, weight="bold")]
    for yv in yticks:
        b.append(f'<line x1="{l}" y1="{Y(yv)}" x2="{r}" y2="{Y(yv)}" stroke="{GRID}"/>' + text(l - 8, Y(yv) + 4, yfmt(yv), 10, INK2, "end"))
    for xv in xs:
        b.append(text(X(xv), bt + 16, str(xv), 10, INK2, "middle"))
    b.append(text((l + r) / 2, bt + 34, xlab, 10, INK2, "middle"))
    pts = " ".join(f"{X(a):.1f},{Y(v):.1f}" for a, v in zip(xs, ys))
    b.append(f'<polyline points="{pts}" fill="none" stroke="{BLUE}" stroke-width="2" stroke-linejoin="round"/>')
    for a, v in zip(xs, ys):
        b.append(f'<circle cx="{X(a):.1f}" cy="{Y(v):.1f}" r="4.5" fill="{BLUE}" stroke="#fff" stroke-width="2"/>')
        if annotate:
            b.append(text(X(a), Y(v) - 10, yfmt(v), 10, INK, "middle"))
    return svg(W, H + 20, "".join(b), title)


def net0_curve():
    xs, ys = [4, 8, 16, 32, 58], [68, 70, 72, 74, 75]
    import math
    l, r = 70, 730
    pos = lambda v: l + (math.log2(v) - 2) / (math.log2(58) - 2) * (r - l)
    return line("Acerto da net0 na jogada mais visitada, conforme o número de partidas de treino",
                xs, ys, "partidas de treino (escala logarítmica)", "", 66, 76, pos, [66, 68, 70, 72, 74, 76],
                lambda v: f"{v:.0f}%")


def k_ramp():
    W, H, l, r, t, bt = 760, 200, 70, 730, 40, 160
    X = lambda v: l + v / 600 * (r - l)
    Y = lambda v: bt - v / 1.6 * (bt - t)
    b = [text(10, 18, "O k da mistura na raiz ao longo da partida (sharp.py, k_at)", 12, INK, weight="bold")]
    for yv in (0, 0.5, 1.0, 1.5):
        b.append(f'<line x1="{l}" y1="{Y(yv)}" x2="{r}" y2="{Y(yv)}" stroke="{GRID}"/>' + text(l - 8, Y(yv) + 4, f"{yv:.1f}".replace(".", ","), 10, INK2, "end"))
    for xv in (0, 100, 200, 300, 400, 500, 600):
        b.append(text(X(xv), bt + 16, str(xv), 10, INK2, "middle"))
    b.append(text((l + r) / 2, bt + 34, "turno", 10, INK2, "middle"))
    b.append(f'<line x1="{l}" y1="{Y(1)}" x2="{r}" y2="{Y(1)}" stroke="{INK2}" stroke-dasharray="4 3"/>')
    b.append(text(r, Y(1) - 6, "k = 1: só a MLP", 10, INK2, "end"))
    pts = f"{X(0)},{Y(1.5)} {X(100)},{Y(1.5)} {X(400)},{Y(0.5)} {X(600)},{Y(0.5)}"
    b.append(f'<polyline points="{pts}" fill="none" stroke="{BLUE}" stroke-width="2.5" stroke-linejoin="round"/>')
    b.append(text(X(50), Y(1.5) - 8, "MLP afiada (k > 1)", 10, INK, "middle"))
    b.append(text(X(500), Y(0.5) - 8, "metade net1, metade MLP", 10, INK, "middle"))
    return svg(W, H + 20, "".join(b), "k ao longo da partida")


def fovea_targets():
    items = [("só a janela, alvo de visitas", 0.397), ("foveada, alvo de visitas", 0.397),
             ("MLP larga 1024–512–256, visitas", 0.385), ("CNN na janela 31×31, visitas", 0.408),
             ("só a janela, alvo de valor", 0.506), ("foveada, alvo de valor", 0.557)]
    return bars("Acerto nas posições difíceis do conjunto de referência, por rede e alvo",
                items, 0.6, lambda v: f"{v:.3f}".replace(".", ","), highlight={5},
                note="O salto veio do alvo (visitas → valor de cada jogada), não do tamanho da rede.")


def shared_depth():
    return bars("Profundidade média da árvore, em jogadas nossas", [("8 árvores separadas", 8.1), ("1 árvore partilhada pelos 8 núcleos", 12.2)],
                14, lambda v: f"{v:.1f}".replace(".", ","), highlight={1},
                note="A partilhada é ~7% mais lenta por iteração; nas partidas, −0,10 [−0,99; +0,80] em 9 jogos (empate).")


def kept():
    items = [("ihavenomouthbutimustscream", 0.93), ("MotoGPt", 0.70), ("tron-labs", 0.64), ("nós", 0.56)]
    return bars("Parte do território do turno 200 que fica na região onde cada equipa se isola (mediana)",
                items, 1.0, lambda v: f"{v:.2f}".replace(".", ","), highlight={3},
                note="28 partidas da equipa docente, 9 a 17 nov. (experiments/2026-11-17-kept-space).")


def internal():
    items = [("MCTS com rede (as três redes)", 6.18), ("MCTS sem rede", 6.92), ("minimax paranoico", 8.77),
             ("alfa-beta", 13.68), ("greedy_space", 14.20)]
    return bars("Torneio interno: lugar médio em 64 partidas de 17 riders a 1 s (menor é melhor)",
                items, 17, lambda v: f"{v:.2f}".replace(".", ","), highlight={0},
                note="O MCTS com rede ficou entre 6,05 e 6,30 conforme a rede; a barra mostra o meio desse intervalo.")


FIGS = {"forest": forest, "net0": net0_curve, "k": k_ramp, "fovea": fovea_targets, "shared": shared_depth,
        "kept": kept, "internal": internal}
