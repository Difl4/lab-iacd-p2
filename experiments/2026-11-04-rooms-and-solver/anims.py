"""Small step-by-step animations for the concepts in report.html: frames of a cell grid (one character
per cell, see STYLE in report.py) or of an SVG, played by one script (ANIM_JS)."""

import json

PATH_CH = "p"


def colour(r, c, first):
    """'a' for the colour entered first (the parity of `first`), 'b' for the other."""
    return "a" if (r + c) % 2 == first else "b"


def walk(rows, path, head, done_text, step_text, lost_ch="l", trail=False):
    """Frames of a path through `rows`: visited cells numbered, the head moving, unvisited room cells lost at the end."""
    grid = [list(r) for r in rows]
    frames = [{"rows": ["".join(r) for r in grid], "labels": [[head[0], head[1], "H"]], "text": step_text(0)}]
    labels = []
    for k, (r, c) in enumerate(path, start=1):
        if trail:                       # the game's view: the trail behind, H where the rider is now
            grid[r][c] = PATH_CH
            shown = [*labels, [r, c, "H"]]
        else:
            shown = [[head[0], head[1], "H"], *labels, [r, c, str(k)]]
        labels.append([r, c, str(k)])
        frames.append({"rows": ["".join(row) for row in grid], "labels": shown, "text": step_text(k), "mark": [r, c]})
    final = [list(r) for r in frames[-1]["rows"]]
    lost = 0
    for y, row in enumerate(final):
        for x, ch in enumerate(row):
            if ch not in "#H" and (y, x) not in set(map(tuple, path)) and ch != ".":
                final[y][x] = lost_ch
                lost += 1
    frames.append({"rows": ["".join(r) for r in final], "labels": frames[-1]["labels"], "text": done_text(lost)})
    return frames


def longest_path(rows, start):
    """Exhaustive longest simple path from the cell next to `start` over non-wall cells (small diagrams only)."""
    free = {(y, x) for y, r in enumerate(rows) for x, ch in enumerate(r) if ch not in "#H"}
    best = []

    def dfs(cell, path, seen):
        nonlocal best
        if len(path) > len(best):
            best = list(path)
        y, x = cell
        for dy, dx in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            n = (y + dy, x + dx)
            if n in free and n not in seen:
                seen.add(n)
                path.append(n)
                dfs(n, path, seen)
                path.pop()
                seen.discard(n)

    y, x = start
    for dy, dx in ((-1, 0), (0, 1), (1, 0), (0, -1)):
        n = (y + dy, x + dx)
        if n in free:
            dfs(n, [n], {n})
    return best


def parity_frames():
    room = [(r, c) for r in (1, 2, 3) for c in range(1, 6)]
    first = (1 + 1) % 2
    line = lambda r: "".join(colour(r, c, first) for c in range(1, 6))  # noqa: E731
    rows = ["#######", "H" + line(1) + "#", "#" + line(2) + "#", "#" + line(3) + "#", "#######"]
    path = [(1, c) for c in range(1, 6)] + [(2, c) for c in range(5, 0, -1)] + [(3, c) for c in range(1, 6)]
    na = sum(colour(r, c, first) == "a" for r, c in room)

    def step(k):
        if k == 0:
            return f"{na} amarelas, {len(room) - na} azuis: limite 2 · {len(room) - na} + 1 = {len(room)}"
        r, c = path[k - 1]
        return f"passo {k}: {'amarela' if colour(r, c, first) == 'a' else 'azul'}: as cores alternam"
    return walk(rows, path, (1, 0), lambda lost: f"{len(path)} de {len(room)}: limite atingido", step)


def parity_short_frames():
    first = (2 + 1) % 2                                     # the head enters (2, 1): the minority colour
    rows = ["#####"] + ["".join("H" if (r, c) == (2, 0) else "#" if c in (0, 4) else colour(r, c, first)
                                for c in range(5)) for r in (1, 2, 3)] + ["#####"]
    path = [(2, 1), (1, 1), (1, 2), (1, 3), (2, 3), (3, 3), (3, 2), (3, 1)]

    def step(k):
        if k == 0:
            return "4 amarelas (a cor em que se entra), 5 azuis: limite 2 · 4 = 8 de 9"
        return f"passo {k}"
    return walk(rows, path, (2, 0), lambda lost: f"8 de 9: a célula a vermelho fica sempre perdida", step)


def choke_frames():
    room = ["#########", "#rrr#rrr#", "#rrrrrrr#", "#rrr#rrr#", "#########"]
    return [{"rows": room, "labels": [], "text": "uma região (azul): duas salas ligadas por uma só célula"},
            {"rows": ["#########", "#rrr#rrr#", "#rXrrrrr#", "#rrr#rrr#", "#########"], "labels": [[2, 2, "X"]],
             "text": "ocupar uma célula dentro da sala: o resto continua ligado, não é um estrangulamento"},
            {"rows": room, "labels": [], "text": "e a célula da ligação?"},
            {"rows": ["#########", "#111#222#", "#111X222#", "#111#222#", "#########"], "labels": [[2, 4, "X"]],
             "text": "ocupada, a região parte-se em dois pedaços (verde, laranja): é um estrangulamento"},
            {"rows": ["#########", "#111#222#", "#111*222#", "#111#222#", "#########"], "labels": [],
             "text": "o estrangulamento (magenta) separa as duas salas (verde, laranja)"}]


def ring_frames():
    ring = ["rrrrrr", "r####r", "r####r", "rrrrrr"]
    return [{"rows": ring, "labels": [], "text": "uma região em anel (azul) à volta de um bloco: entre duas células há "
                                                 "sempre dois caminhos, por isso nenhuma é um estrangulamento"},
            {"rows": ["rrXrrr", "r####r", "r####r", "rrrrrr"], "labels": [[0, 2, "X"]],
             "text": "ocupar X não desliga nada (o anel tem dois lados), mas o anel passa a ser uma linha"},
            {"rows": ["rrXrrr", "r####r", "r####r", "rr?rrr"], "labels": [[0, 2, "X"], [3, 2, "?"]],
             "text": "e agora, ocupar uma célula da linha, longe de X?"},
            {"rows": ["11X222", "1####2", "1####2", "11X222"], "labels": [[0, 2, "X"], [3, 2, "?"]],
             "text": "a linha parte-se em dois pedaços: esta célula passou a ser um estrangulamento"},
            {"rows": ["*rXr**", "*####*", "*####*", "******"], "labels": [[0, 2, "X"]],
             "text": "o mesmo para todas as células da linha (magenta), mesmo longe de X; só as duas pontas "
                     "ao lado de X não, porque tirá-las não parte nada"}]


TWO_ROOMS = ["#########", "#rrr#rrr#", "Hrrrrrrr#", "#rrr#rrr#", "#########"]


def rider_frames(cross_early):
    """The rider filling two rooms joined by one cell: crossing it at once, or after filling the first room."""
    if cross_early:
        prefix = [(2, 1), (2, 2), (2, 3), (2, 4)]
        rest = [list(r) for r in TWO_ROOMS]
        for y in range(1, 4):
            for x in range(0, 4):
                if rest[y][x] != "#":
                    rest[y][x] = "#"
        rest[2][4] = "H"
        path = prefix + longest_path(["".join(r) for r in rest], (2, 4))
        intro = "atravessa logo a ligação"
    else:
        path = longest_path(TWO_ROOMS, (2, 0))
        intro = "enche a primeira sala e só depois atravessa"
    total = sum(ch == "r" for row in TWO_ROOMS for ch in row)

    def step(k):
        return intro if k == 0 else f"passo {k}" + (": atravessa a ligação" if path[k - 1] == (2, 4) else "")
    return walk(TWO_ROOMS, path, (2, 0), lambda lost: f"{len(path)} de {total} células; {lost} perdidas", step,
                trail=True)


TREE = ["#########", "#111#222#", "H111*222#", "#111#222#", "##*######", "##3######", "##3######", "#########"]


def tree_frames():
    path = longest_path(TREE, (2, 0))
    rooms = {"1": "sala verde", "2": "sala laranja", "3": "corredor roxo", "*": "estrangulamento"}

    def step(k):
        if k == 0:
            return "duas saídas a partir da sala verde, as duas são becos"
        r, c = path[k - 1]
        return f"passo {k}: {rooms.get(TREE[r][c], '')}"
    return walk(TREE, path, (2, 0), lambda lost: f"{len(path)} células, o máximo (busca exaustiva); {lost} a vermelho "
                                                  f"ficam perdidas, entre elas o corredor roxo", step)


def check_frames(split):
    if not split:
        rows = ["#######", "#.....#", "#.....#", "#######"]
        return [{"rows": rows, "labels": [], "text": "S = 10"},
                {"rows": ["#######", "#X....#", "#.....#", "#######"], "labels": [[1, 1, "X"]],
                 "text": "X ocupada; vizinhas livres: um só grupo"},
                {"rows": ["#######", "#X....#", "#.....#", "#######"], "labels": [[1, 1, "X"]], "text": "S = 10 − 1 = 9, sem flood fill"}]
    rows = ["#########", "#...#...#", "#.......#", "#...#...#", "#########"]
    return [{"rows": rows, "labels": [], "text": "S = 19"},
            {"rows": ["#########", "#...#...#", "#...X...#", "#...#...#", "#########"], "labels": [[2, 4, "X"]],
             "text": "X ocupada; vizinhas livres: dois grupos separados"},
            {"rows": ["#########", "#111#222#", "#111X222#", "#111#222#", "#########"], "labels": [[2, 4, "X"]],
             "text": "flood fill: duas regiões, 9 e 9"}]


def timeline_frames(example):
    """Frames of the death turns of one game's isolated riders: our rider's real death, then with the look-ahead."""
    W, H, L, R = 640, 110, 30, 20
    lo, hi = min(example["others"] + [example["actual"]]) - 20, max(example["others"] + [example["better"]]) + 20
    x = lambda t: L + (t - lo) / (hi - lo) * (W - L - R)  # noqa: E731

    def svg(our, passed, show_better):
        out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" class="chart">',
               f'<line x1="{L}" x2="{W - R}" y1="60" y2="60" class="gridline"/>']
        for t in example["others"]:
            cls = "tl-passed" if passed and example["actual"] < t < example["better"] else "tl-other"
            out.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="44" y2="76" class="{cls}"/>')
        out.append(f'<circle cx="{x(example["actual"]):.1f}" cy="60" r="7" class="pt-agent"/>'
                   f'<text x="{x(example["actual"]):.1f}" y="96" text-anchor="middle" class="axis">real: turno {example["actual"]}</text>')
        if show_better:
            out.append(f'<line x1="{x(example["actual"]):.1f}" x2="{x(our):.1f}" y1="30" y2="30" class="tl-arrow"/>'
                       f'<circle cx="{x(our):.1f}" cy="60" r="7" class="pt-heur"/>'
                       f'<text x="{x(our):.1f}" y="22" text-anchor="end" class="axis">antevisão: turno {our}</text>')
        out.append("</svg>")
        return "".join(out)
    b = example["better"]
    return [{"svg": svg(None, False, False), "text": f"jogo {example['game']}: traços = mortes dos outros riders isolados; "
                                                      f"o ponto laranja morre no turno {example['actual']} (lugar {example['rank_actual']:g})"},
            {"svg": svg(b, False, True), "text": f"a encher com antevisão morreria no turno {b}"},
            {"svg": svg(b, True, True), "text": f"passa {example['passed']} riders: lugar {example['rank_better']:g}"}]


def anim(frames, ms=700, label="animação"):
    return (f'<div class="anim" data-ms="{ms}" aria-label="{label}"><div class="anim-view"></div>'
            f'<div class="anim-controls"><button type="button" class="a-play">▶</button>'
            f'<button type="button" class="a-back">◀</button><button type="button" class="a-fwd">▶|</button>'
            f'<input type="range" class="a-step" min="0" value="0" aria-label="passo">'
            f'<span class="anim-text"></span></div>'
            f'<script type="application/json">{json.dumps(frames, ensure_ascii=False)}</script></div>')


ANIM_JS = """<script>
(() => {
  const FILL = {"#": "--trail", ".": "--free", "r": "--region", "?": "--region", "a": "--cola", "b": "--colb", "H": "--fg", "X": "--no", "*": "--choke",
                "1": "--room1", "2": "--room2", "3": "--room3", "p": "--path", "l": "--lost"};
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  function gridSvg(f, cell) {
    const h = f.rows.length, w = f.rows[0].length;
    let s = `<svg viewBox="0 0 ${w * cell} ${h * cell}" width="${w * cell}" height="${h * cell}" role="img">`;
    f.rows.forEach((row, y) => [...row].forEach((ch, x) => {
      const mark = f.mark && f.mark[0] === y && f.mark[1] === x;
      s += `<rect x="${x * cell + 1}" y="${y * cell + 1}" width="${cell - 2}" height="${cell - 2}" rx="4" fill="${css(FILL[ch])}"` +
           (mark ? ` stroke="${css("--fg")}" stroke-width="3"` : "") + "/>";
    }));
    (f.labels || []).forEach(([y, x, t]) => {
      const dark = "#Hb1*p".includes(f.rows[y][x]) || f.rows[y][x] === "X";
      s += `<text x="${x * cell + cell / 2}" y="${y * cell + cell * .66}" text-anchor="middle" font-size="${cell * .42}" ` +
           `font-weight="600" fill="${dark ? "#fff" : "#1d1d1b"}">${t}</text>`;
    });
    return s + "</svg>";
  }
  document.querySelectorAll(".anim").forEach(el => {
    const frames = JSON.parse(el.querySelector("script").textContent), ms = Number(el.dataset.ms);
    const view = el.querySelector(".anim-view"), text = el.querySelector(".anim-text"), play = el.querySelector(".a-play");
    const slider = el.querySelector(".a-step");
    slider.max = frames.length - 1;
    let k = 0, timer = null;
    const draw = () => {
      const f = frames[k]; view.innerHTML = f.svg || gridSvg(f, 34); text.textContent = f.text || ""; slider.value = k;
    };
    slider.oninput = () => { stop(); k = Number(slider.value); draw(); };
    const stop = () => { clearInterval(timer); timer = null; play.textContent = "▶"; };
    play.onclick = () => {
      if (timer) return stop();
      if (k >= frames.length - 1) k = 0;
      play.textContent = "❚❚"; draw();
      timer = setInterval(() => { if (k >= frames.length - 1) return stop(); k++; draw(); }, ms);
    };
    el.querySelector(".a-back").onclick = () => { stop(); k = Math.max(0, k - 1); draw(); };
    el.querySelector(".a-fwd").onclick = () => { stop(); k = Math.min(frames.length - 1, k + 1); draw(); };
    draw();
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  });
})();
</script>"""
