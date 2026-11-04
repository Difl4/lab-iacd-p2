"""Writes report.html from results/: the analysis for the team, with real boards drawn as images.

    python harvest.py && python fill.py && python report.py
"""

import base64
import json
import socket
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from harvest import N, rooms  # noqa: E402

# --- images --------------------------------------------------------------------------------------

TRAIL, OUTSIDE, REGION, LOST, HEAD, CHOKE = (60, 60, 64), (236, 234, 229), (176, 205, 240), (226, 84, 72), (0, 0, 0), (200, 40, 160)


def png(rgb, scale):
    """A data: URI for an (h, w, 3) uint8 image, each cell drawn as scale x scale pixels."""
    img = np.repeat(np.repeat(rgb, scale, 0), scale, 1)
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(data).decode()


def centre(mask):
    """Row and column shifts that make the region contiguous on the torus (its largest empty band at the edge)."""
    def shift(used):
        idx = np.nonzero(used)[0]
        if len(idx) == 0:
            return 0
        gaps = np.diff(np.r_[idx, idx[0] + N])
        k = int(np.argmax(gaps))
        return -int((idx[(k + 1) % len(idx)]))
    return shift(mask.any(1)), shift(mask.any(0))


ROOM_COLOURS = ((124, 195, 141), (233, 163, 91), (143, 141, 224))


def picture(board, mask, head, path=None, chokes=(), room_cells=(), margin=2, max_px=520):
    """The region and its surroundings, cropped; the path coloured from green (first) to orange (last),
    or the rooms in colours (`room_cells`: one list of cells per room) and the choke cells in magenta."""
    dr, dc = centre(mask)
    roll = lambda a: np.roll(np.roll(a, dr, 0), dc, 1)  # noqa: E731
    b, m = roll(board), roll(mask)
    rgb = np.empty((N, N, 3), np.uint8)
    rgb[:] = OUTSIDE
    rgb[b == 1] = TRAIL
    rgb[m == 1] = REGION
    moved = lambda rc: ((rc[0] + dr) % N, (rc[1] + dc) % N)  # noqa: E731
    if path is not None:
        used = np.zeros((N, N), bool)
        for k, cell in enumerate(path):
            r, c = moved(cell)
            t = k / max(len(path) - 1, 1)
            rgb[r, c] = (int(60 + 180 * t), int(170 - 40 * t), int(90 - 50 * t))
            used[r, c] = True
        rgb[(m == 1) & ~used] = LOST
    for k, cells in enumerate(room_cells):
        for cell in cells:
            rgb[moved(cell)] = ROOM_COLOURS[k % len(ROOM_COLOURS)]
    for cell in chokes:
        rgb[moved(cell)] = CHOKE
    rgb[moved(head)] = HEAD
    rows, cols = np.nonzero(m)
    r0, r1 = max(rows.min() - margin, 0), min(rows.max() + margin + 1, N)
    c0, c1 = max(cols.min() - margin, 0), min(cols.max() + margin + 1, N)
    crop = rgb[r0:r1, c0:c1]
    scale = max(2, min(12, max_px // max(crop.shape[:2])))
    return png(crop, scale), crop.shape[1] * scale


# --- hand-drawn diagrams (inline SVG, themed) -----------------------------------------------------

STYLE = {"#": "var(--trail)", ".": "var(--free)", "a": "var(--cola)", "b": "var(--colb)", "H": "var(--fg)",
         "X": "var(--no)", "*": "var(--choke)", "1": "var(--room1)", "2": "var(--room2)", "3": "var(--room3)"}


def grid(rows, cell=22, labels=None):
    h, w = len(rows), len(rows[0])
    out = [f'<svg viewBox="0 0 {w * cell} {h * cell}" width="{w * cell}" height="{h * cell}" role="img">']
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            out.append(f'<rect x="{x * cell + 1}" y="{y * cell + 1}" width="{cell - 2}" height="{cell - 2}" rx="3" '
                       f'fill="{STYLE[ch]}"/>')
            if labels and (y, x) in labels:
                out.append(f'<text x="{x * cell + cell / 2}" y="{y * cell + cell * .68}" text-anchor="middle" '
                           f'font-size="{cell * .55}" fill="var(--bg)">{labels[(y, x)]}</text>')
    out.append("</svg>")
    return "".join(out)


def figure(svg_or_img, caption):
    return f'<figure>{svg_or_img}<figcaption>{caption}</figcaption></figure>'


# --- charts ---------------------------------------------------------------------------------------

def scatter(regions):
    W, H, L, B = 640, 300, 52, 36
    xs = lambda s: L + (np.log10(s) - 0) / (np.log10(5000)) * (W - L - 12)  # noqa: E731
    ys = lambda q: 12 + (1 - q / 1.02) * (H - B - 12)  # noqa: E731
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" class="chart">']
    for q in (0.0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line x1="{L}" x2="{W - 12}" y1="{ys(q):.1f}" y2="{ys(q):.1f}" class="gridline"/>'
                   f'<text x="{L - 8}" y="{ys(q) + 4:.1f}" text-anchor="end" class="axis">{q:.0%}</text>')
    for s in (1, 10, 100, 1000):
        out.append(f'<text x="{xs(s):.1f}" y="{H - 14}" text-anchor="middle" class="axis">{s}</text>')
    out.append(f'<text x="{(W + L) / 2}" y="{H - 1}" text-anchor="middle" class="axis">tamanho da região (células, escala log)</text>')
    for x in regions:
        if x["bound"] <= 0 or x["agent_censored"]:
            continue
        a = min(x["agent_used"] / x["bound"], 1.02)
        h = min(x["fill"] / x["bound"], 1.02)
        out.append(f'<circle cx="{xs(x["size"]):.1f}" cy="{ys(a):.1f}" r="4" class="pt-agent"/>')
        out.append(f'<circle cx="{xs(x["size"]):.1f}" cy="{ys(h):.1f}" r="3" class="pt-heur"/>')
    out.append("</svg>")
    return "".join(out)


def bars(games):
    W, H, L = 640, 40 + 26 * len(games), 70
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" class="chart">']
    for i, g in enumerate(games):
        y = 10 + 26 * i
        sep, end = g["separation_turn"], g["end_turn"]
        sx = lambda t: L + t / 2000 * (W - L - 70)  # noqa: E731
        out.append(f'<text x="{L - 8}" y="{y + 14}" text-anchor="end" class="axis">jogo {g["game"]}</text>'
                   f'<rect x="{L}" y="{y}" width="{sx(sep) - L:.1f}" height="18" rx="3" class="bar-play"/>'
                   f'<rect x="{sx(sep):.1f}" y="{y}" width="{sx(end) - sx(sep):.1f}" height="18" rx="3" class="bar-fill"/>'
                   f'<text x="{sx(end) + 6:.1f}" y="{y + 14}" class="axis">{(end - sep) / end:.0%}</text>')
    out.append(f'<text x="{L}" y="{H - 6}" class="axis">0</text><text x="{L + (W - L - 70)}" y="{H - 6}" '
               f'text-anchor="end" class="axis">turno 2000</text></svg>')
    return "".join(out)


# --- the step-by-step player -----------------------------------------------------------------------

def trace(board, mask, head, path, label):
    """Everything the player needs for one fill: the cropped board, when each cell was used, and when
    each unused cell stopped being reachable (lost)."""
    from harvest import region_of
    dr, dc = centre(mask)
    moved = lambda rc: ((rc[0] + dr) % N, (rc[1] + dc) % N)  # noqa: E731
    b, m = np.roll(np.roll(board, dr, 0), dc, 1), np.roll(np.roll(mask, dr, 0), dc, 1)
    rows, cols = np.nonzero(m)
    r0, r1 = max(rows.min() - 1, 0), min(rows.max() + 2, N)
    c0, c1 = max(cols.min() - 1, 0), min(cols.max() + 2, N)
    h, w = r1 - r0, c1 - c0
    used_at = np.zeros((N, N), np.int32)
    lost_at = np.zeros((N, N), np.int32)
    work = board.copy()
    reach_series, lost_series, lost = [], [], 0
    for k, (r, c) in enumerate(path, start=1):
        work[r, c] = 1
        used_at[moved((r, c))] = k
        reach = np.roll(np.roll(region_of(work, r, c), dr, 0), dc, 1)
        newly = (m == 1) & (used_at == 0) & (lost_at == 0) & (reach == 0)
        lost_at[newly] = k
        lost += int(newly.sum())
        reach_series.append(int(reach.sum()))
        lost_series.append(lost)
    jumps = [k for k in range(1, len(lost_series)) if lost_series[k] - lost_series[k - 1] > 10]
    base = np.where(b == 1, 1, np.where(m == 1, 2, 0))[r0:r1, c0:c1]
    hr, hc = moved(head)
    return {"label": label, "w": int(w), "h": int(h), "base": "".join(map(str, base.ravel())),
            "used": used_at[r0:r1, c0:c1].ravel().tolist(), "lost": lost_at[r0:r1, c0:c1].ravel().tolist(),
            "path": [int((moved(rc)[0] - r0) * w + moved(rc)[1] - c0) for rc in path],
            "head": int((hr - r0) * w + hc - c0), "size": int(m.sum()),
            "reach": reach_series, "lostSeries": lost_series, "error": (jumps[0] + 1) if jumps else 0}


def player(examples):
    return PLAYER.replace("__DATA__", json.dumps(examples, separators=(",", ":")))


PLAYER = """<div class="player">
  <div class="controls">
    <select id="pl-example" aria-label="exemplo"></select>
    <button id="pl-play" type="button">▶ jogar</button>
    <button id="pl-back" type="button" aria-label="passo atrás">◀</button>
    <button id="pl-fwd" type="button" aria-label="passo à frente">▶|</button>
    <button id="pl-error" type="button">ir ao erro</button>
    <label>velocidade <input id="pl-speed" type="range" min="1" max="60" value="20"></label>
  </div>
  <input id="pl-step" type="range" min="0" max="1" value="0" aria-label="passo">
  <canvas id="pl-canvas"></canvas>
  <div id="pl-info" class="info"></div>
  <p class="note"><span class="key" style="background:var(--free)"></span>ainda alcançável
  <span class="key" style="background:var(--path)"></span>já percorrida (mais clara = mais recente)
  <span class="key" style="background:var(--lost)"></span>perdida: deixou de ser alcançável sem ser usada
  <span class="key" style="background:var(--trail)"></span>rasto</p>
</div>
<script>
(() => {
  const EX = __DATA__;
  const $ = id => document.getElementById(id);
  const sel = $("pl-example"), slider = $("pl-step"), canvas = $("pl-canvas"), ctx = canvas.getContext("2d");
  EX.forEach((e, i) => sel.add(new Option(e.label, i)));
  let ex = EX[0], step = 0, timer = null;
  const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  function size() {
    const avail = Math.min(canvas.parentElement.clientWidth - 2, 760);
    const cell = Math.max(3, Math.floor(avail / ex.w));
    canvas.width = ex.w * cell; canvas.height = ex.h * cell; return cell;
  }
  function draw() {
    const cell = size(), n = ex.path.length;
    const col = { out: css("--card"), trail: css("--trail"), free: css("--free"), lost: css("--lost"), head: css("--fg") };
    for (let i = 0; i < ex.w * ex.h; i++) {
      const b = ex.base[i], u = ex.used[i], l = ex.lost[i];
      let c = b === "1" ? col.trail : b === "0" ? col.out : col.free;
      if (b === "2" && u && u <= step) {
        const age = Math.min(1, (step - u) / Math.max(40, n / 6));
        c = `hsl(${140 - 110 * (u / n)}, 60%, ${62 - 22 * age}%)`;
      } else if (b === "2" && l && l <= step) c = col.lost;
      ctx.fillStyle = c;
      ctx.fillRect((i % ex.w) * cell, Math.floor(i / ex.w) * cell, cell, cell);
    }
    const at = step ? ex.path[step - 1] : ex.head;
    ctx.fillStyle = col.head;
    ctx.fillRect((at % ex.w) * cell, Math.floor(at / ex.w) * cell, cell, cell);
    const reach = step ? ex.reach[step - 1] : ex.size, lost = step ? ex.lostSeries[step - 1] : 0;
    $("pl-info").innerHTML = `passo <b>${step}</b> de ${n} · células usadas <b>${step}</b> · ainda alcançáveis <b>${reach}</b>` +
      ` · perdidas <b>${lost}</b> · região inicial ${ex.size}` +
      (ex.error && step >= ex.error ? ` · <span class="bad">perdeu ${ex.lostSeries[ex.error - 1]} células no passo ${ex.error}</span>` : "");
    slider.value = step;
  }
  function load(i) { ex = EX[i]; slider.max = ex.path.length; step = 0; stop(); draw(); $("pl-error").disabled = !ex.error; }
  function stop() { clearInterval(timer); timer = null; $("pl-play").textContent = "▶ jogar"; }
  function play() {
    if (timer) return stop();
    if (step >= ex.path.length) step = 0;
    $("pl-play").textContent = "❚❚ pausa";
    timer = setInterval(() => {
      const per = Math.max(1, Math.round(Number($("pl-speed").value) * ex.path.length / 2000));
      step = Math.min(ex.path.length, step + per); draw();
      if (step >= ex.path.length) stop();
    }, 40);
  }
  sel.onchange = () => load(Number(sel.value));
  slider.oninput = () => { step = Number(slider.value); draw(); };
  $("pl-play").onclick = play;
  $("pl-back").onclick = () => { stop(); step = Math.max(0, step - 1); draw(); };
  $("pl-fwd").onclick = () => { stop(); step = Math.min(ex.path.length, step + 1); draw(); };
  $("pl-error").onclick = () => { stop(); step = Math.max(0, ex.error - 3); draw(); };
  window.addEventListener("resize", draw);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  load(0);
})();
</script>"""


# --- the page -------------------------------------------------------------------------------------

def pct(x):
    return f"{100 * x:.0f}%".replace(".", ",")


def main():
    data = json.loads((HERE / "results" / f"{socket.gethostname()}.json").read_text())
    z = np.load(HERE / "results" / "regions.npz")
    fills_npz = np.load(HERE / "results" / "fills.npz")
    fills, ahead = fills_npz["paths"], fills_npz["lookahead"]
    regions, games = data["regions"], data["games"]

    def path_of(k, source=None):
        p = (fills if source is None else source)[k]
        return [tuple(map(int, rc)) for rc in p[p[:, 0] >= 0]]

    def structure(rec):
        """(choke cells, cells of each room, largest first) of a harvested region."""
        mask = z["masks"][rec["index"]]
        cells = [tuple(map(int, rc)) for rc in zip(*np.nonzero(mask))]
        cut, comps = rooms(cells, tuple(rec["head"]))
        big = sorted((c - {-1} for c in comps if len(c) >= 3), key=len, reverse=True)
        return [cells[v] for v in cut if v != -1], [[cells[v] for v in c] for c in big]

    k_corr = max((k for k, x in enumerate(regions) if 25 <= x["size"] <= 400 and x["rooms"] >= 2 and x["chokes"] >= 3),
                 key=lambda k: (regions[k]["rooms"], regions[k]["chokes"]))
    k_good = max((k for k, x in enumerate(regions) if 600 <= x["size"] <= 1600 and x["fill"] >= x["bound"]),
                 key=lambda k: regions[k]["size"])
    k_bad = min(range(len(regions)), key=lambda k: regions[k]["fill"] / max(regions[k]["bound"], 1))
    pics = {}
    x = regions[k_corr]
    chokes, room_cells = structure(x)
    img, w = picture(z["boards"][x["index"]], z["masks"][x["index"]], tuple(x["head"]), None, chokes, room_cells,
                     max_px=360)
    pics["corr"] = (f'<img src="{img}" width="{w}" alt="região real" class="board">', x)

    after = [(g["end_turn"] - g["separation_turn"]) / g["end_turn"] for g in games]
    dead = [x for x in regions if not x["agent_censored"] and x["bound"] > 0]
    greedy = [x for x in dead if x["agent"] == "greedy_space"]
    waste_agent = sum(x["bound"] - x["agent_used"] for x in greedy)
    waste_heur = sum(x["bound"] - x["fill"] for x in greedy)
    optimal = sum(x["fill"] >= x["bound"] for x in regions)
    small = [x for x in regions if "longest" in x]
    bound_exact = sum(x["proven"] for x in small)

    def band(lo, hi):
        s = [x for x in regions if lo <= x["size"] <= hi]
        return (f'<tr><td>{lo}–{hi if hi < 20000 else "…"}</td><td>{len(s)}</td>'
                f'<td>{np.median([x["rooms"] for x in s]):.0f}</td><td>{np.median([x["chokes"] for x in s]):.0f}</td>'
                f'<td>{np.median([x["max_room_width"] for x in s]):.0f}</td><td>{sum(x["rooms_with_holes"] > 0 for x in s)}</td>'
                f'<td>{sum(x["fill"] >= x["bound"] for x in s)} de {len(s)}</td></tr>')

    def example(k, source, label):
        x = regions[k]
        return trace(z["boards"][x["index"]], z["masks"][x["index"]], tuple(x["head"]), path_of(k, source), label)

    bad_x, good_x = regions[k_bad], regions[k_good]
    examples = [example(k_bad, fills, f"Pior caso, heurística simples ({bad_x['fill']} de {bad_x['bound']})"),
                example(k_bad, ahead, f"Pior caso, a olhar 2 jogadas à frente ({bad_x['fill_lookahead']} de {bad_x['bound']})"),
                example(k_good, fills, f"Uma sala cheia até ao limite ({good_x['fill']} de {good_x['bound']})")]
    worst_trace = examples[0]
    optimal2 = sum(x["fill_lookahead"] >= x["bound"] for x in regions)
    short1 = sum(x["bound"] - x["fill"] for x in regions)
    short2 = sum(x["bound"] - x["fill_lookahead"] for x in regions)
    worse2 = [x for x in regions if x["fill_lookahead"] < x["fill"]]
    corr_img, corr = pics["corr"]
    machine = f'commit <code>{data["commit"][:7]}</code>{" (+ esta pasta)" if data["dirty"] else ""}, Python {data["python"]}, NumPy {data["numpy"]}'

    html = TEMPLATE.format(
        share=pct(np.median(after)), share_lo=pct(min(after)), share_hi=pct(max(after)),
        n_regions=len(regions), optimal=optimal, waste_agent=f"{waste_agent:,}".replace(",", " "),
        waste_heur=f"{waste_heur:,}".replace(",", " "), n_greedy=len(greedy),
        recovered=pct(1 - waste_heur / max(waste_agent, 1)),
        bound_exact=bound_exact, n_small=len(small), holed=sum(x["rooms_with_holes"] > 0 for x in regions),
        bars=bars(games), scatter=scatter(regions),
        parity_fig=figure(grid(["#######", "Hababa#", "#babab#", "#ababa#", "#######"]),
                          "Uma sala 3×5 ao lado da cabeça (preto). A primeira jogada entra numa célula amarela: "
                          "8 amarelas e 7 azuis dão 2 · 7 + 1 = 15, todas as células. Com duas amarelas a mais, "
                          "uma delas ficaria sempre por usar, jogasse-se como se jogasse."),
        check_ok=grid(["...", "#X.", "##."]), check_split=grid(["#.#", "#X#", "#.#"]),
        ring=grid(["......", ".####.", ".####.", "......"]),
        ring_cut=grid(["*.X.**", "*####*", "*####*", "******"]),
        tree_fig=figure(grid(["#########", "#111#222#", "H111*222#", "#111#222#", "##*######", "##3######",
                              "##3######", "#########"]),
                        "Uma árvore de salas: a cabeça entra na sala verde; o estrangulamento à direita leva à sala "
                        "laranja, o de baixo ao corredor roxo. As duas saídas são becos: só se pode acabar num, "
                        "por isso o solver escolhe qual das duas deixar."),
        corr_fig=figure(corr_img, f"Uma região real de {corr['size']} células, isolada: duas salas (verde, "
                        f"{corr['room_sizes'][0]} células; laranja, {corr['room_sizes'][1]}), corredores (azul) e "
                        f"{corr['chokes']} estrangulamentos (magenta); preto é a cabeça. O limite das cores é "
                        f"{corr['bound']}; a busca exaustiva encontrou {corr.get('longest', '?')} sem o provar, a "
                        f"heurística {corr['fill']}. É o único caso pequeno em que as duas não chegam ao limite."),
        player=player(examples), bad_lost=worst_trace["lostSeries"][worst_trace["error"] - 1] if worst_trace["error"] else 0,
        bad_error=worst_trace["error"], bad_ahead=bad_x["fill_lookahead"], bad_bound=bad_x["bound"],
        optimal2=optimal2, short1=f"{short1:,}".replace(",", " "), short2=f"{short2:,}".replace(",", " "),
        n_worse2=len(worse2), worse2_max=max((x["fill"] - x["fill_lookahead"] for x in worse2), default=0),
        bands="".join(band(lo, hi) for lo, hi in ((1, 80), (81, 500), (501, 2000), (2001, 20000))),
        machine=machine)
    (HERE / "report.html").write_text(html)
    print(f"wrote {HERE / 'report.html'} ({len(html) // 1024} KiB)")


TEMPLATE = """<!doctype html>
<html lang="pt">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Salas e solver de enchimento</title>
<style>
  :root {{
    --bg: #fbfaf8; --fg: #1d1d1b; --muted: #5f5e5a; --line: #e3e1dc; --card: #ffffff; --accent: #2f6fd6;
    --do: #1f7a3d; --do-bg: #e5f4e4; --no: #a2322b; --no-bg: #fbebeb; --code-bg: #f0efec;
    --trail: #3c3c40; --free: #e6e3dc; --cola: #f2c14e; --colb: #5b8def; --choke: #c828a0;
    --room1: #7cc38d; --room2: #e9a35b; --room3: #8f8de0; --agent: #e07b39; --heur: #2f6fd6;
    --lost: #e25448; --path: #5fb878;
  }}
  @media (prefers-color-scheme: dark) {{
    :root:not([data-theme="light"]) {{
      --bg: #1b1b1a; --fg: #ecebe7; --muted: #a9a7a1; --line: #353431; --card: #232321; --accent: #7aa7f0;
      --do: #8fd19e; --do-bg: #1f3324; --no: #f0a39d; --no-bg: #3d2220; --code-bg: #2d2c2a;
      --trail: #8a8a90; --free: #34332f; --agent: #f0a06a; --heur: #7aa7f0;
    }}
  }}
  :root[data-theme="dark"] {{
    --bg: #1b1b1a; --fg: #ecebe7; --muted: #a9a7a1; --line: #353431; --card: #232321; --accent: #7aa7f0;
    --do: #8fd19e; --do-bg: #1f3324; --no: #f0a39d; --no-bg: #3d2220; --code-bg: #2d2c2a;
    --trail: #8a8a90; --free: #34332f; --agent: #f0a06a; --heur: #7aa7f0;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--fg);
         font: 16px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }}
  main {{ max-width: 820px; margin: 0 auto; padding: 32px 16px 64px; }}
  h1 {{ font-size: 1.7rem; line-height: 1.25; margin: 0 0 4px; }}
  .meta {{ color: var(--muted); font-size: .9rem; margin-bottom: 28px; }}
  h2 {{ font-size: 1.2rem; margin: 40px 0 10px; padding-top: 16px; border-top: 1px solid var(--line); }}
  h3 {{ font-size: 1.02rem; margin: 22px 0 6px; }}
  p {{ margin: 8px 0; }}
  .lead {{ font-size: 1.05rem; }}
  code {{ background: var(--code-bg); padding: 1px 5px; border-radius: 4px; font-size: .88em;
         font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace; overflow-wrap: anywhere; }}
  ul, ol {{ padding-left: 22px; margin: 8px 0; }}
  li {{ margin: 6px 0; }}
  .scroll {{ overflow-x: auto; margin: 12px 0; border: 1px solid var(--line); border-radius: 8px; background: var(--card); }}
  table {{ border-collapse: collapse; width: 100%; font-size: .93rem; min-width: 560px; }}
  th, td {{ text-align: left; vertical-align: top; padding: 9px 12px; border-bottom: 1px solid var(--line); }}
  th {{ font-weight: 600; color: var(--muted); font-size: .82rem; text-transform: uppercase; letter-spacing: .03em; }}
  tr:last-child td {{ border-bottom: none; }}
  .facts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin: 14px 0; }}
  .fact {{ background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; }}
  .fact b {{ display: block; font-size: 1.25rem; }}
  .fact span {{ color: var(--muted); font-size: .85rem; }}
  pre {{ background: var(--code-bg); padding: 12px 14px; border-radius: 8px; overflow-x: auto; font-size: .85rem; }}
  .note {{ color: var(--muted); font-size: .88rem; }}
  figure {{ margin: 16px 0; padding: 12px; background: var(--card); border: 1px solid var(--line); border-radius: 8px;
           overflow-x: auto; }}
  figure svg, figure img {{ display: block; max-width: 100%; height: auto; margin: 0 auto; }}
  figcaption {{ color: var(--muted); font-size: .88rem; margin-top: 8px; }}
  .pair {{ display: flex; gap: 16px; flex-wrap: wrap; align-items: flex-start; justify-content: center; }}
  .pair > div {{ text-align: center; font-size: .85rem; color: var(--muted); }}
  .board {{ image-rendering: pixelated; border-radius: 4px; }}
  .chart .axis {{ fill: var(--muted); font-size: 12px; }}
  .chart .gridline {{ stroke: var(--line); }}
  .pt-agent {{ fill: var(--agent); opacity: .75; }}
  .pt-heur {{ fill: var(--heur); }}
  .bar-play {{ fill: var(--line); }}
  .bar-fill {{ fill: var(--accent); }}
  .player {{ margin: 16px 0; padding: 12px; background: var(--card); border: 1px solid var(--line); border-radius: 8px; }}
  .player .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 8px; font-size: .9rem; }}
  .player select, .player button {{ font: inherit; font-size: .9rem; padding: 4px 10px; border-radius: 6px;
           border: 1px solid var(--line); background: var(--bg); color: var(--fg); cursor: pointer; }}
  .player button:disabled {{ opacity: .4; cursor: default; }}
  .player input[type=range] {{ accent-color: var(--accent); }}
  #pl-step {{ width: 100%; margin: 4px 0 10px; }}
  #pl-canvas {{ display: block; margin: 0 auto; max-width: 100%; image-rendering: pixelated; border-radius: 4px; }}
  .player .info {{ font-size: .9rem; margin-top: 8px; font-variant-numeric: tabular-nums; }}
  .bad {{ color: var(--no); font-weight: 600; }}
  .key {{ display: inline-block; width: 11px; height: 11px; border-radius: 3px; vertical-align: -1px; margin: 0 4px 0 10px; }}
</style>
</head>
<body>
<main>

<h1>Salas e solver de enchimento</h1>
<div class="meta">Experiência de 4 de novembro de 2026 · {machine}</div>

<p class="lead">Quando um rider fica sozinho numa região, mais nada do que os outros fazem o afeta: só
conta quantas células ainda consegue percorrer. Nos nossos jogos isso acontece cedo, e a partir daí
um bom <b>solver de enchimento</b> joga de forma exata onde uma rede ou uma heurística desperdiçam
células. Esta análise mede quanto vale, com regiões de jogos reais.</p>

<div class="facts">
  <div class="fact"><b>{share}</b><span>de cada jogo (mediana) depois de todos os riders estarem isolados</span></div>
  <div class="fact"><b>{bound_exact} de {n_small}</b><span>regiões pequenas em que o limite das cores é a resposta exata</span></div>
  <div class="fact"><b>{optimal} de {n_regions}</b><span>regiões que uma heurística simples enche de forma comprovadamente ótima</span></div>
  <div class="fact"><b>{waste_agent}</b><span>células deixadas por usar pelo <code>greedy_space</code> depois de isolado ({waste_heur} com a heurística)</span></div>
</div>

<h2>1. Porque importa</h2>
<p>Um rider está <b>isolado</b> quando nenhuma cabeça adversária toca a sua região. Daí em diante a
classificação decide-se só pela ordem das mortes, e cada célula desperdiçada é um turno a menos. Em
10 jogos com seed (14 riders: 10 <code>greedy_space</code> + 4 <code>safe_random</code>), a separação
total chega entre os turnos 400 e 1733; em mediana, <b>{share}</b> de cada jogo (de {share_lo} a
{share_hi}) é só enchimento:</p>
{bars}
<p class="note"><span class="key" style="background:var(--line)"></span>até à separação
<span class="key" style="background:var(--accent)"></span>depois: cada rider sozinho na sua região.</p>
<p>Também é a parte mais inútil do treino: jogos de self-play podem parar na separação e receber a
classificação final calculada, com valores exatos em vez de estimados.</p>

<h2>2. As ideias</h2>

<h3>O limite das cores</h3>
<p>Pinta-se o tabuleiro como um tabuleiro de xadrez (128 é par, por isso a pintura é coerente através
das bordas). Cada jogada muda de cor, logo um caminho alterna cores. Se a região tem <code>a</code>
células da cor em que se entra primeiro e <code>b</code> da outra, nenhum caminho usa mais do que</p>
<pre>2 · min(a, b) + (1 se a &gt; b, senão 0)</pre>
<p>células. É um <b>limite superior garantido</b>: um enchimento que o atinja é ótimo, provado.</p>
{parity_fig}

<h3>Células de estrangulamento e salas</h3>
<p>Uma <b>célula de estrangulamento</b> (ponto de articulação) é uma célula que, ocupada, desliga a
região. Entre elas ficam as <b>salas</b>, de qualquer forma. Um algoritmo linear (Tarjan) encontra-as
todas de uma vez, ao custo de um flood fill. As salas não se cortam onde as paredes mudam de direção:
uma fronteira larga deixa o caminho atravessar várias vezes, por isso só os estrangulamentos separam.</p>
<p>A estrutura não é local: ocupar uma célula pode transformar um corredor inteiro, longe dela, em
estrangulamentos.</p>
<div class="pair"><div>{ring}<br>anel: dois caminhos à volta, nenhum estrangulamento</div>
<div>{ring_cut}<br>cortado em X: só um caminho, cada célula é um estrangulamento</div></div>

<h3>A árvore de salas</h3>
<p>Um estrangulamento só se atravessa uma vez. Uma sala com uma só porta é um beco: entra-se e acaba-se
lá, por isso fica para o fim. Uma sala de passagem entra-se por uma porta e sai-se por outra, e se dá
para a cobrir toda depende da paridade e das cores das duas portas. O melhor enchimento é um caminho
pela árvore: passa por algumas salas e acaba num beco.</p>
{tree_fig}

<h3>Atualizar em vez de recalcular</h3>
<p>Quase sempre uma jogada só tira uma célula à região: o espaço passa de S a S − 1. Só é preciso
recontar se a célula tomada pode partir a região, e isso vê-se nas 8 células à volta:</p>
<div class="pair"><div>{check_ok}<br>um só grupo livre à volta de X: S − 1</div>
<div>{check_split}<br>dois grupos: pode partir, recontar</div></div>
<p>Medido em <code>experiments/2026-11-04-incremental-space</code>: 99,4% das células tomadas dispensam o
flood fill. As células de um turno aplicam-se uma de cada vez (duas lado a lado podem partir o que
nenhuma parte sozinha). Para as salas, o que compensa guardar entre turnos é a <b>solução de cada
sala</b>: a maior parte não muda de um turno para o outro.</p>

<h3>Armadilhas para os oponentes</h3>
<p>O mesmo cálculo serve para qualquer rider. Uma jogada vale o nosso espaço utilizável menos o dos
oponentes que importam: um bolso sem saída, uma região com paridade desfavorável do lado por onde
entram, ou um corte no estrangulamento. Em free-for-all só vale a pena prender quem de outra forma
viveria mais do que nós: os outros morrem antes de qualquer forma, e cada jogada gasta em armadilhas
é espaço nosso.</p>

<h2>3. O que os jogos mostram</h2>
<p>{n_regions} regiões, uma por rider no primeiro turno em que fica isolado.</p>
<div class="scroll"><table>
  <tr><th>tamanho</th><th>regiões</th><th>salas (mediana)</th><th>estrangulamentos</th><th>largura da maior sala</th><th>com buracos</th><th>heurística ótima</th></tr>
  {bands}
</table></div>
<ul>
  <li><b>As regiões pequenas são corredores</b>: quase nenhuma sala, largura 1, muitos estrangulamentos.
  Aqui o limite das cores é a resposta exata em {bound_exact} de {n_small} casos (busca exaustiva).</li>
  <li><b>As grandes são uma só sala larga</b> (8 a 45 células de largura, quase sem estrangulamentos). A
  decomposição em salas não as parte, e o varrimento exato linha a linha não chega a estas larguras: é
  aqui que o solver tem de ser bom.</li>
  <li><b>Buracos</b> (rastos dentro de uma sala) aparecem em {holed} de {n_regions} regiões, quase todas grandes.</li>
</ul>
{corr_fig}

<h2>4. Quão bom é um solver simples</h2>
<p>A heurística medida: em cada passo, a jogada cuja região restante tem o melhor limite das cores; em
empate, a vizinha com menos vizinhas livres (encostar à parede). Atinge o limite, e portanto o ótimo
provado, em <b>{optimal} de {n_regions}</b> regiões. Nos {n_greedy} riders <code>greedy_space</code> isolados
que depois morreram, o agente deixou <b>{waste_agent}</b> células por usar; a heurística, nas mesmas
regiões, {waste_heur}: recupera <b>{recovered}</b> do desperdício.</p>
<figure>{scatter}<figcaption>Células usadas a dividir pelo limite das cores, por região.
<span class="key" style="background:var(--agent)"></span>o que o agente fez
<span class="key" style="background:var(--heur)"></span>a heurística. Em cima (100%) é ótimo provado.
</figcaption></figure>
<p>A mediana enche bem dos dois lados; o desperdício concentra-se em poucos casos maus.</p>

<h3>O pior caso, passo a passo</h3>
<p>Escolha um exemplo e carregue em jogar, ou arraste a barra. "Ir ao erro" salta para o momento em que a
região se parte.</p>
{player}
<p>A cabeça começa numa <b>passagem</b> na parede entre duas salas grandes; as salas só se ligam por essa
coluna, com 4 células de altura. No passo 1 as três jogadas mantêm a região ligada, por isso o limite das
cores empata, e o desempate "encostar à parede" escolhe a célula mais estreita: <b>para dentro da
passagem</b>. Nos passos 2 e 3 continua por ela abaixo sem partir nada. No passo {bad_error} qualquer jogada
separa as duas salas, e <b>{bad_lost} células ficam perdidas</b>. O caminho bom era óbvio: encher uma sala
primeiro, voltar pelo fundo da passagem e encher a outra.</p>
<p>O erro está no passo 1, mas só se vê 3 jogadas depois, e a heurística só olha uma à frente. A
decomposição em salas também não o apanha: a passagem tem 4 células de altura, por isso nenhuma célula
sozinha é um estrangulamento.</p>

<h3>Olhar duas jogadas à frente</h3>
<p>A mesma heurística, mas cada jogada é avaliada pelo melhor limite das cores depois de mais duas jogadas
nossas (cerca de 1 ms por jogada): nesta região usa <b>{bad_ahead} de {bad_bound}</b> células. Em todas as
{n_regions} regiões, a falta até ao limite desce de {short1} para <b>{short2}</b> células, e chega ao ótimo
provado em {optimal2} (contra {optimal}). Não é grátis: em {n_worse2} regiões grandes acaba umas células
pior (no máximo {worse2_max}). Corrige o erro da passagem, não é o solver final.</p>

<h3>Porque não deixar uma rede aprender isto?</h3>
<ul>
  <li><b>O erro é desta heurística, não do solver.</b> Uma regra de 1 jogada falhou numa passagem;
  olhar 2 jogadas à frente corrige-o, e este tabuleiro passa a ser um teste. Um solver falha de forma
  visível (abaixo do limite) e corrige-se com código.</li>
  <li><b>Uma rede também pode falhar aqui, e não se sabe quando.</b> Encher uma região é um puzzle
  combinatório (o caminho mais longo em grelhas com buracos é NP-difícil); uma rede aprende padrões
  aproximados, vê só uma janela de 31×31, e no self-play vê poucos enchimentos.</li>
  <li><b>Não é uma escolha exclusiva.</b> O solver pode gerar os exemplos de treino de uma rede, ou
  verificar o que ela propõe. E há uma régua comum: o limite das cores. Se uma rede encher estas
  {n_regions} regiões melhor do que o solver, usa-se a rede.</li>
</ul>

<h2>5. Para cada tipo de agente</h2>
<ul>
  <li><b>Todos</b>: depois da separação, o solver joga e o modelo deixa de ser consultado.</li>
  <li><b>Procura (minimax, MCTS)</b>: posições com todos isolados são finais, com valor exato pela ordem
  dos enchimentos; o espaço utilizável (salas + cores) é melhor avaliação do que o espaço alcançável.</li>
  <li><b>Redes (AlphaZero, RL)</b>: a rede só aprende a parte interativa; o self-play pára na separação
  com valores exatos; o espaço utilizável e o mapa de salas (canal "alcançável") servem de entrada.</li>
</ul>

<h2>6. Próximos passos</h2>
<ol>
  <li>Um agente <code>greedy_space</code> + solver, comparado com o <code>greedy_space</code> em
  <code>tron.evaluate</code>: a medida que conta é a classificação em muitos jogos, não as células.</li>
  <li>Um solver melhor nas salas grandes, sempre medido contra o limite das cores.</li>
  <li>O espaço utilizável como feature partilhada, se a diferença para o alcançável for grande antes da separação.</li>
</ol>

<h2>7. Limites</h2>
<ul>
  <li>Tabuleiros de agentes simples: agentes fortes cortam regiões de propósito e as formas mudam.</li>
  <li>{n_regions} regiões de 10 jogos; riders ainda vivos no fim do jogo ficam fora das contas do agente.</li>
  <li>O limite das cores pode não ser atingível em salas com buracos: aí "abaixo do limite" não quer dizer
  "abaixo do ótimo".</li>
  <li>A busca exaustiva só cobre regiões até 80 células.</li>
</ul>

<h2>Reproduzir</h2>
<pre>cd experiments/2026-11-04-rooms-and-solver
python harvest.py     # regiões isoladas de 10 jogos: results/regions.npz e results/&lt;máquina&gt;.json
python fill.py        # a heurística em cada região
python report.py      # esta página</pre>

</main>
</body>
</html>
"""


if __name__ == "__main__":
    main()
