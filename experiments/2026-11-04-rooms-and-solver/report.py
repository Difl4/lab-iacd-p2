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
from anims import (ANIM_JS, anim, choke_frames, parity_frames, rider_frames, walk, parity_short_frames, ring_frames,  # noqa: E402
                   timeline_frames)
from rank_effect import INF, effects, rank  # noqa: E402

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


def picture(board, mask, head, path=None, chokes=(), room_cells=(), margin=2, max_px=520, window=None):
    """The region and its surroundings, cropped; the path coloured from green (first) to orange (last),
    or the rooms in colours (`room_cells`: one list of cells per room) and the choke cells in magenta."""
    # centre on the window when there is one, so none of its edges wraps around the torus
    dr, dc = (N // 2 - window[0], N // 2 - window[1]) if window is not None else centre(mask)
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
    if window is not None:                       # (row, col, k): the k x k view around a cell, outlined
        wr, wc = moved(window[:2])
        half = window[2] // 2
        for i in range(-half, half + 1):
            for cell in ((wr - half, wc + i), (wr + half, wc + i), (wr + i, wc - half), (wr + i, wc + half)):
                y, x = cell[0] % N, cell[1] % N
                rgb[y, x] = (rgb[y, x] // 3 + np.array((240, 180, 0)) * 2 // 3).astype(np.uint8)
    rows, cols = np.nonzero(m)
    r0, r1 = max(rows.min() - margin, 0), min(rows.max() + margin + 1, N)
    c0, c1 = max(cols.min() - margin, 0), min(cols.max() + margin + 1, N)
    if window is not None:                       # keep the whole window in view
        r0, r1 = max(min(r0, wr - half - 1), 0), min(max(r1, wr + half + 2), N)
        c0, c1 = max(min(c0, wc - half - 1), 0), min(max(c1, wc + half + 2), N)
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
  <span class="key" style="background:hsl(110, 60%, 50%)"></span>já percorrida (mais clara = mais recente)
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


def compare_player(examples):
    return COMPARE.replace("__DATA__", json.dumps(examples, separators=(",", ":")))


COMPARE = """<div class="player">
  <div class="controls">
    <button id="cp-play" type="button">▶ jogar</button>
    <button id="cp-back" type="button" aria-label="passo atrás">◀</button>
    <button id="cp-fwd" type="button" aria-label="passo à frente">▶|</button>
  </div>
  <input id="cp-step" type="range" min="0" max="1" value="0" aria-label="passo">
  <div id="cp-grid" class="cgrid"></div>
</div>
<script>
(() => {
  const EX = __DATA__, $ = id => document.getElementById(id);
  const n = Math.max(...EX.map(e => e.path.length));
  const slider = $("cp-step"); slider.max = n;
  const grid = $("cp-grid");
  const cells = EX.map(() => { const d = document.createElement("div"); d.innerHTML = '<canvas></canvas><div class="info"></div>'; grid.appendChild(d); return d; });
  const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  let step = 0, timer = null;
  function drawOne(ex, box) {
    const canvas = box.querySelector("canvas"), info = box.querySelector(".info"), ctx = canvas.getContext("2d");
    const widest = Math.max(...EX.map(e => e.w)), tallest = Math.max(...EX.map(e => e.h));
    const cell = Math.max(2, Math.floor(Math.min(box.clientWidth - 4, 380) / Math.max(widest, tallest)));   // same scale for all
    canvas.width = ex.w * cell; canvas.height = ex.h * cell;
    const k = Math.min(step, ex.path.length);
    for (let i = 0; i < ex.w * ex.h; i++) {
      const b = ex.base[i], u = ex.used[i], l = ex.lost[i];
      let c = b === "1" ? css("--trail") : b === "0" ? css("--card") : css("--free");
      if (b === "2" && u && u <= k) c = css("--path");
      else if (b === "2" && l && l <= k) c = css("--lost");
      ctx.fillStyle = c; ctx.fillRect((i % ex.w) * cell, Math.floor(i / ex.w) * cell, cell, cell);
    }
    const at = k ? ex.path[k - 1] : ex.head;
    ctx.fillStyle = css("--fg"); ctx.fillRect((at % ex.w) * cell, Math.floor(at / ex.w) * cell, cell, cell);
    const lost = k ? ex.lostSeries[k - 1] : 0;
    info.innerHTML = `<b>${ex.label}</b><br>usadas <b>${k}</b> · perdidas <b>${lost}</b>` +
      (k >= ex.path.length ? ` · <b>fim: ${ex.path.length}</b>` : "");
  }
  function draw() { EX.forEach((ex, i) => drawOne(ex, cells[i])); slider.value = step; }
  function stop() { clearInterval(timer); timer = null; $("cp-play").textContent = "▶ jogar"; }
  $("cp-play").onclick = () => {
    if (timer) return stop();
    if (step >= n) step = 0;
    $("cp-play").textContent = "❚❚ pausa";
    timer = setInterval(() => { step = Math.min(n, step + Math.max(1, Math.round(n / 300))); draw(); if (step >= n) stop(); }, 40);
  };
  slider.oninput = () => { stop(); step = Number(slider.value); draw(); };
  $("cp-back").onclick = () => { stop(); step = Math.max(0, step - 1); draw(); };
  $("cp-fwd").onclick = () => { stop(); step = Math.min(n, step + 1); draw(); };
  window.addEventListener("resize", draw);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  draw();
})();
</script>"""


def crop_rows(board, mask, head, margin=1):
    """The region as diagram rows: '#' trail, 'r' region, 'H' head, '.' outside; with the shift and offset used."""
    dr, dc = centre(mask)
    b, m = np.roll(np.roll(board, dr, 0), dc, 1), np.roll(np.roll(mask, dr, 0), dc, 1)
    rows, cols = np.nonzero(m)
    r0, r1 = max(rows.min() - margin, 0), min(rows.max() + margin + 1, N)
    c0, c1 = max(cols.min() - margin, 0), min(cols.max() + margin + 1, N)
    hr, hc = (head[0] + dr) % N, (head[1] + dc) % N
    out = []
    for r in range(r0, r1):
        out.append("".join("H" if (r, c) == (hr, hc) else "r" if m[r, c] else "#" if b[r, c] else "."
                           for c in range(c0, c1)))
    return out, (lambda rc: (((rc[0] + dr) % N) - r0, ((rc[1] + dc) % N) - c0))


def bias_chart(regions):
    """Share of the colour bound used, simple vs irregular regions, for each fill (grouped bars)."""
    rows = [x for x in regions if "fill_tree" in x and x["size"] >= 20]
    simple = [x for x in rows if x["chokes"] == 0 and x["rooms"] <= 1 and x["rooms_with_holes"] == 0]
    other = [x for x in rows if x not in simple]
    fills = (("greedy_space (enche sozinho)", "agent_used"), ("2 jogadas à frente, limite das cores", "fill_lookahead"),
             ("2 jogadas à frente, árvore de salas", "fill_tree"))
    W, L, R, BAR = 640, 250, 70, 16
    out = [f'<svg viewBox="0 0 {W} {30 + 3 * (2 * BAR + 22)}" width="100%" role="img" class="chart">']
    y = 10
    for name, key in fills:
        out.append(f'<text x="{L - 10}" y="{y + BAR + 4}" text-anchor="end" class="axis">{name}</text>')
        for g, cls, tag in ((simple, "bar-simple", "simples"), (other, "bar-irregular", "irregulares")):
            g = [x for x in g if key != "agent_used" or not x["agent_censored"]]
            used = sum(min(x[key], x["bound"]) for x in g) / sum(x["bound"] for x in g)
            w = (W - L - R) * used
            label = f"{100 * used:.1f}%".replace(".", ",")      # the decimal comma only in the label, not in SVG numbers
            out.append(f'<rect x="{L}" y="{y}" width="{w:.1f}" height="{BAR - 2}" rx="3" class="{cls}"/>'
                       f'<text x="{L + w + 6:.1f}" y="{y + BAR - 4}" class="axis">{label}</text>')
            y += BAR
        y += 22
    out.append("</svg>")
    return "".join(out)


# The pair shown in section 6, from `python harvest.py 10 14 wander` (indices into regions-14-wander.npz):
# an irregular region and the largest regular smaller region whose order the weak fill reverses.
WANDER_IRREGULAR, WANDER_REGULAR = 125, 105


# --- the page -------------------------------------------------------------------------------------

def optimal(x, key):
    """Proven optimal: at the colour bound, or equal to the optimum branch and bound proved."""
    return x[key] >= x["bound"] or ("longest" in x and x["proven"] and x[key] >= x["longest"])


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
    optimal_n = sum(optimal(x, "fill") for x in regions)
    small = [x for x in regions if "longest" in x]
    bound_exact = sum(x["longest"] >= x["bound"] for x in small)          # optimum (proven) = colour bound

    tree_rows = [x for x in regions if "fill_tree" in x]
    tree_short_colour = sum(x["bound"] - x["fill_lookahead"] for x in tree_rows)
    tree_short_tree = sum(x["bound"] - x["fill_tree"] for x in tree_rows)
    tree_better = sum(x["fill_tree"] > x["fill_lookahead"] for x in tree_rows)
    tree_worse = sum(x["fill_tree"] < x["fill_lookahead"] for x in tree_rows)
    tree_ms = np.median([x["fill_tree_ms_per_move"] for x in tree_rows])

    def shape_loss():
        """Cells lost against the colour bound, simple regions (no choke cell, one room, no holes) vs the rest."""
        rows = [x for x in regions if "fill_tree" in x and x["size"] >= 20]
        simple = [x for x in rows if x["chokes"] == 0 and x["rooms"] <= 1 and x["rooms_with_holes"] == 0]
        other = [x for x in rows if x not in simple]
        out = ""
        for name, key in (("<code>greedy_space</code> (enche sozinho)", "agent_used"), ("2 jogadas à frente, limite das cores", "fill_lookahead"),
                          ("2 jogadas à frente, árvore de salas", "fill_tree")):
            cells = []
            for g in (simple, other):
                g = [x for x in g if key != "agent_used" or not x["agent_censored"]]
                loss = sum(x["bound"] - min(x[key], x["bound"]) for x in g) / sum(x["bound"] for x in g)
                cells.append(f"{100 * loss:.1f}%".replace(".", ","))
            out += f"<tr><td>{name}</td><td>{cells[0]}</td><td>{cells[1]}</td></tr>"
        return out

    def proof_bars():
        """One bar per size range: regions where the proof finished (green) and where time ran out (grey)."""
        bands = ((1, 80, "até 80 células"), (81, 500, "81–500"), (501, 2000, "501–2000"), (2001, 20000, "mais de 2000"))
        W, L, R = 640, 120, 90
        out = [f'<svg viewBox="0 0 {W} {20 + 30 * len(bands)}" width="100%" role="img" class="chart">']
        for i, (lo, hi, name) in enumerate(bands):
            s = [x for x in regions if lo <= x["size"] <= hi and "proof_cells" in x]
            done = sum(x["proof_proven"] for x in s)
            y, w = 10 + 30 * i, W - L - R
            out.append(f'<text x="{L - 8}" y="{y + 14}" text-anchor="end" class="axis">{name}</text>'
                       f'<rect x="{L}" y="{y}" width="{w}" height="18" rx="3" class="bar-play"/>'
                       f'<rect x="{L}" y="{y}" width="{w * done / len(s):.1f}" height="18" rx="3" class="bar-proof"/>'
                       f'<text x="{W - R + 8}" y="{y + 14}" class="axis">{done} de {len(s)}</text>')
        return "".join(out) + "</svg>"

    def band(lo, hi):
        s = [x for x in regions if lo <= x["size"] <= hi]
        return (f'<tr><td>{lo}–{hi if hi < 20000 else "…"}</td><td>{len(s)}</td>'
                f'<td>{np.median([x["rooms"] for x in s]):.0f}</td><td>{np.median([x["chokes"] for x in s]):.0f}</td>'
                f'<td>{np.median([x["max_room_width"] for x in s]):.0f}</td><td>{sum(x["rooms_with_holes"] > 0 for x in s)}</td>'
                f'<td>{sum(optimal(x, "fill") for x in s)} de {len(s)}</td></tr>')

    def example(k, source, label):
        x = regions[k]
        return trace(z["boards"][x["index"]], z["masks"][x["index"]], tuple(x["head"]), path_of(k, source), label)

    bad_x, good_x = regions[k_bad], regions[k_good]
    examples = [example(k_bad, fills, f"Pior caso, heurística simples ({bad_x['fill']} de {bad_x['bound']})"),
                example(k_bad, ahead, f"Pior caso, a olhar 2 jogadas à frente ({bad_x['fill_lookahead']} de {bad_x['bound']})"),
                example(k_good, fills, f"Uma sala cheia até ao limite ({good_x['fill']} de {good_x['bound']})")]
    c = regions[k_corr]
    examples.append(example(k_corr, ahead, f"Região de {c['size']} células com duas salas, 2 jogadas à frente "
                                           f"({c['fill_lookahead']} de {c['bound']})"))
    examples.append(trace(z["boards"][c["index"]], z["masks"][c["index"]], tuple(c["head"]),
                          [tuple(p) for p in c["longest_path"]],
                          f"A mesma região, ótimo provado por branch and bound ({c['longest']} de {c['bound']})"))
    worst_trace = examples[0]

    def rank_example():
        """The isolated greedy_space rider whose look-ahead fill passes the most riders (scenario A)."""
        best = None
        for g in games:
            deaths = [INF if d is None else d for d in g["deaths"]]
            for x in (r for r in regions if r["game"] == g["game"]):
                if x["agent"] != "greedy_space" or x["agent_censored"] or x["bound"] == 0:
                    continue
                i = x["rider"]
                others = [deaths[j] for j in range(len(deaths)) if j != i]
                better = x["turn"] + x["fill_lookahead"] + 1
                passed = sum(deaths[i] < o < better for o in others)
                if best is None or passed > best["passed"]:
                    best = {"game": g["game"], "actual": deaths[i], "better": better, "passed": passed,
                            "others": [o for o in others if o != INF],
                            "rank_actual": rank(deaths[i], others), "rank_better": rank(better, others)}
        return best
    optimal2 = sum(optimal(x, "fill_lookahead") for x in regions)
    short1 = sum(x["bound"] - x["fill"] for x in regions)
    short2 = sum(x["bound"] - x["fill_lookahead"] for x in regions)
    worse2 = [x for x in regions if x["fill_lookahead"] < x["fill"]]
    eff = effects(data)["A"]
    signed = lambda v: f"{v:+.2f}".replace(".", ",")  # noqa: E731
    look, perf = eff["lookahead"], eff["perfect"]
    import lookahead
    from tree_bound import usable_after
    from fill import fill as weak_fill
    from harvest import region_of as reach

    def tree_fill(board, head):
        saved, lookahead.bound_after = lookahead.bound_after, usable_after
        try:
            return lookahead.fill_lookahead(board, head, 2)
        finally:
            lookahead.bound_after = saved

    # the training example comes from games where half the riders wander (wander.py): their trails leave
    # irregular regions, which the greedy-only games barely do
    wdata = json.loads((HERE / "results" / f"{socket.gethostname()}-14-wander.json").read_text())
    wz = np.load(HERE / "results" / "regions-14-wander.npz")
    wreg = {x["index"]: x for x in wdata["regions"]}
    a_rec, b_rec = wreg[WANDER_IRREGULAR], wreg[WANDER_REGULAR]
    board_a, head_a, mask_a = wz["boards"][a_rec["index"]], tuple(a_rec["head"]), wz["masks"][a_rec["index"]]
    board_b, head_b, mask_b = wz["boards"][b_rec["index"]], tuple(b_rec["head"]), wz["masks"][b_rec["index"]]
    weak_a, weak_b = weak_fill(board_a, head_a), weak_fill(board_b, head_b)
    path_a, path_b = tree_fill(board_a, head_a), tree_fill(board_b, head_b)
    size_a, size_b = int(mask_a.sum()), int(mask_b.sum())
    bias_player = compare_player([
        trace(board_a, mask_a, head_a, weak_a, f"irregular, {size_a} células: enchimento fraco"),
        trace(board_a, mask_a, head_a, path_a, f"irregular, {size_a} células: enchimento bom"),
        trace(board_b, mask_b, head_b, weak_b, f"regular, {size_b} células: enchimento fraco"),
        trace(board_b, mask_b, head_b, path_b, f"regular, {size_b} células: enchimento bom")])
    xs = next(x for x in regions if "longest" in x and x["proven"] and x["longest"] < x["bound"] and x["size"] <= 30)
    rows16, moved16 = crop_rows(z["boards"][xs["index"]], z["masks"][xs["index"]], tuple(xs["head"]))
    head16 = moved16(tuple(xs["head"]))
    path16 = [moved16(tuple(p)) for p in xs["longest_path"]]
    bound_anim = anim(walk(rows16, path16, head16,
                           lambda lost: f"{len(path16)} células: o melhor possível (provado); o limite das cores dizia "
                                        f"{xs['bound']}. As {lost} a vermelho nenhum enchimento usa.",
                           lambda k: "uma região real isolada; o limite das cores diz "
                                     f"{xs['bound']} células" if k == 0 else f"passo {k}", trail=True),
                      450, "limite contra enchimento real")
    import window_proof as wp
    proof_imgs = []
    for big_left in (True, False):
        board = wp.region(big_left, wp.K)
        path, _, _ = wp.optimum(board)
        img, w = picture(board, reach(board, *wp.HEAD), wp.HEAD, path, max_px=760, window=(*wp.HEAD, wp.K))
        proof_imgs.append((f'<img src="{img}" width="{w}" alt="região" class="board">', wp.first_move(path), len(path)))
    window_fig = "".join(
        f'<figure>{im}<figcaption>{name}: o ótimo começa para a <b>{move}</b> ({n} células); a amarelo, uma janela de '
        f'{wp.K}×{wp.K}; verde a laranja, o caminho; vermelho, o que fica de fora</figcaption></figure>'
        for name, (im, move, n) in zip(("A", "B"), proof_imgs))
    window_rows = ""
    for k in wp.SIZES:
        ok, best, move_a, move_b, wrong = wp.check(k)
        window_rows += (f"<tr><td>{k}×{k}</td><td>{'sim' if ok else 'NÃO'}</td><td>{best}</td>"
                        f"<td>{move_a} / {move_b}</td><td>{wrong}</td></tr>")
    corr_img, corr = pics["corr"]
    machine = f'commit <code>{data["commit"][:7]}</code>{" (+ esta pasta)" if data["dirty"] else ""}, Python {data["python"]}, NumPy {data["numpy"]}'

    html = TEMPLATE.format(
        share=pct(np.median(after)), share_lo=pct(min(after)), share_hi=pct(max(after)),
        n_regions=len(regions), optimal=optimal_n, waste_agent=f"{waste_agent:,}".replace(",", " "),
        waste_heur=f"{waste_heur:,}".replace(",", " "), n_greedy=len(greedy),
        recovered=pct(1 - waste_heur / max(waste_agent, 1)),
        bound_exact=bound_exact, n_small=len(small), holed=sum(x["rooms_with_holes"] > 0 for x in regions),
        bars=bars(games), scatter=scatter(regions),
        parity_fig='<div class="pair">' + anim(parity_frames(), 450, "limite das cores, sala 3×5") +
                   anim(parity_short_frames(), 600, "limite das cores, sala 3×3") + "</div>",
        choke_fig=anim(choke_frames(), 2200, "estrangulamento"),
        rider_fig='<div class="pair">' + anim(rider_frames(True), 500, "atravessar logo") +
                  anim(rider_frames(False), 500, "caminho mais longo") + "</div>",
        ring_fig=anim(ring_frames(), 2200, "anel cortado"),
        timeline=anim(timeline_frames(rank_example()), 1600, "efeito na classificação"),
        anim_js=ANIM_JS,
        corr_fig=figure(corr_img, f"Região real de {corr['size']} células: duas salas (verde, "
                        f"{corr['room_sizes'][0]} células; laranja, {corr['room_sizes'][1]}), corredores (azul) e "
                        f"{corr['chokes']} estrangulamentos (magenta); preto é a cabeça. Limite das cores {corr['bound']}; "
                        f"ótimo provado {corr['longest']}; 2 jogadas à frente {corr['fill_lookahead']}; heurística "
                        f"{corr['fill']}. No leitor da secção 4."),
        sep_lo=min(g['separation_turn'] for g in games), sep_hi=max(g['separation_turn'] for g in games),
        rank_look_abs=f"{look[0]:.2f}".replace(".", ","),
        rank_look=signed(look[0]), rank_lo=signed(look[1]), rank_hi=signed(look[2]),
        rank_gain1=pct(look[3]), rank_lose=pct(look[4]), rank_n=look[5],
        rank_perf=signed(perf[0]), rank_plo=signed(perf[1]), rank_phi=signed(perf[2]),
        rank_pgain1=pct(perf[3]), rank_plose=pct(perf[4]),
        player=player(examples), bad_lost=worst_trace["lostSeries"][worst_trace["error"] - 1] if worst_trace["error"] else 0,
        bad_error=worst_trace["error"], bad_ahead=bad_x["fill_lookahead"], bad_bound=bad_x["bound"],
        optimal2=optimal2, short1=f"{short1:,}".replace(",", " "), short2=f"{short2:,}".replace(",", " "),
        n_worse2=len(worse2), worse2_max=max((x["fill"] - x["fill_lookahead"] for x in worse2), default=0),
        proof_bars=proof_bars(), shape_rows=shape_loss(),
        window_fig=window_fig, window_rows=window_rows, window_sizes=", ".join(f"{k}×{k}" for k in wp.SIZES),
        bias_chart=bias_chart(regions), bias_player=bias_player, bound_anim=bound_anim,
        a_size=size_a, a_weak=len(weak_a), a_good=len(path_a),
        b_size=size_b, b_weak=len(weak_b), b_good=len(path_b),
        tree_n=len(tree_rows), tree_short_colour=tree_short_colour, tree_short_tree=tree_short_tree,
        tree_better=tree_better, tree_worse=tree_worse, tree_ms=f"{tree_ms:.1f}".replace(".", ","),
        proof_done=sum(x["proof_proven"] for x in regions if x["size"] <= 500),
        proof_small=sum(1 for x in regions if x["size"] <= 500),
        proof_cut=sum(not x["proof_proven"] for x in regions),
        proof_cut_worse=sum((not x["proof_proven"]) and x["proof_cells"] < x["fill_lookahead"] for x in regions),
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
    --lost: #e25448; --path: #2f6fd6; --region: #b0cdf0;
  }}
  @media (prefers-color-scheme: dark) {{
    :root:not([data-theme="light"]) {{
      --bg: #1b1b1a; --fg: #ecebe7; --muted: #a9a7a1; --line: #353431; --card: #232321; --accent: #7aa7f0;
      --do: #8fd19e; --do-bg: #1f3324; --no: #f0a39d; --no-bg: #3d2220; --code-bg: #2d2c2a;
      --trail: #8a8a90; --free: #34332f; --agent: #f0a06a; --heur: #7aa7f0; --region: #3b5a80;
    }}
  }}
  :root[data-theme="dark"] {{
    --bg: #1b1b1a; --fg: #ecebe7; --muted: #a9a7a1; --line: #353431; --card: #232321; --accent: #7aa7f0;
    --do: #8fd19e; --do-bg: #1f3324; --no: #f0a39d; --no-bg: #3d2220; --code-bg: #2d2c2a;
    --trail: #8a8a90; --free: #34332f; --agent: #f0a06a; --heur: #7aa7f0; --region: #3b5a80;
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
  .bar-proof {{ fill: var(--do); }}
  .bar-simple {{ fill: var(--do); }}
  .bar-irregular {{ fill: var(--agent); }}
  #cp-step {{ width: 100%; margin: 4px 0 10px; }}
  .cgrid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px 12px; }}
  .cgrid > div {{ text-align: center; font-size: .85rem; }}
  .cgrid canvas {{ display: block; margin: 0 auto 4px; max-width: 100%; image-rendering: pixelated; border-radius: 4px; }}
  @media (max-width: 560px) {{ .cgrid {{ grid-template-columns: 1fr; }} }}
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
  .anim {{ margin: 12px 0; padding: 12px; background: var(--card); border: 1px solid var(--line); border-radius: 8px;
           flex: 1 1 280px; }}
  .anim-view svg {{ display: block; max-width: 100%; height: auto; margin: 0 auto; }}
  .anim-controls {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-top: 10px; font-size: .88rem; }}
  .anim-controls button {{ font: inherit; padding: 2px 9px; border-radius: 6px; border: 1px solid var(--line);
           background: var(--bg); color: var(--fg); cursor: pointer; }}
  .anim-controls .a-step {{ flex: 1 1 100px; accent-color: var(--accent); }}
  .anim-text {{ flex: 1 1 100%; color: var(--muted); min-height: 2.6em; }}
  .tl-other {{ stroke: var(--muted); stroke-width: 2; }}
  .tl-passed {{ stroke: var(--do); stroke-width: 4; }}
  .tl-arrow {{ stroke: var(--heur); stroke-width: 2; stroke-dasharray: 4 3; }}
  .key {{ display: inline-block; width: 11px; height: 11px; border-radius: 3px; vertical-align: -1px; margin: 0 4px 0 10px; }}
</style>
</head>
<body>
<main>

<h1>Salas e solver de enchimento</h1>
<div class="meta">Experiência de 4 de novembro de 2026 · {machine}</div>

<p class="lead">Um rider fica <b>isolado</b> quando nenhuma cabeça adversária toca a sua região: a partir
daí só conta quantas células ainda percorre. Esta experiência mede as regiões isoladas, quão perto do
ótimo as enche um solver simples, e quanto isso muda a classificação.</p>

<p class="note">Fonte de todos os números: 10 jogos com seed, 14 riders (10 <code>greedy_space</code> +
4 <code>safe_random</code>), {n_regions} regiões isoladas. São agentes fracos: os números descrevem estes
jogos, não a competição.</p>

<div class="facts">
  <div class="fact"><b>{share}</b><span>de cada jogo (mediana) depois de todos isolados</span></div>
  <div class="fact"><b>{optimal2} de {n_regions}</b><span>regiões cheias de forma ótima (provado), a olhar 2 jogadas à frente</span></div>
  <div class="fact"><b>{rank_look}</b><span>lugares por rider isolado com esse enchimento (IC 95% {rank_lo} a {rank_hi})</span></div>
  <div class="fact"><b>{rank_perf}</b><span>lugares com um enchimento perfeito: o mesmo</span></div>
</div>

<h2>1. Separação</h2>
<p>A separação total (todos os riders isolados) chegou entre os turnos {sep_lo} e {sep_hi}. Parte de cada jogo
depois dela:</p>
{bars}
<p class="note"><span class="key" style="background:var(--line)"></span>até à separação
<span class="key" style="background:var(--accent)"></span>depois</p>

<h2>2. Conceitos</h2>

<h3>Limite das cores</h3>
<p>Com o tabuleiro pintado como um tabuleiro de xadrez, cada jogada muda de cor. Uma região com
<code>a</code> células da cor em que se entra primeiro e <code>b</code> da outra permite no máximo</p>
<pre>2 · min(a, b) + (1 se a &gt; b, senão 0)</pre>
<p>células. Um enchimento que chegue a este número é ótimo. O limite pode ser inatingível em certas formas;
em regiões até 80 células o ótimo prova-se por branch and bound.</p>
<p class="note">Amarelo: a cor em que se entra primeiro; azul: a outra; preto (H): a cabeça; vermelho:
células perdidas.</p>
{parity_fig}

<h3>Estrangulamentos e salas</h3>
<p>Um <b>estrangulamento</b> é uma célula que, ocupada, parte a região em pedaços. Os estrangulamentos
separam as <b>salas</b>. Encontram-se todos numa passagem linear (Tarjan).</p>
<p class="note">Azul: a região; X: a célula ocupada; ?: a célula a testar; verde e laranja: os pedaços
ou as salas; magenta: estrangulamentos.</p>
{choke_fig}
<p>Ocupar uma célula pode criar estrangulamentos longe dela:</p>
{ring_fig}

<h3>Árvore de salas</h3>
<p>Um estrangulamento só se atravessa uma vez: o rasto fecha-o. Uma sala com uma só porta é um beco: entra-se
e acaba-se lá. O melhor caminho passa por algumas salas e acaba num beco.</p>
<p class="note">H: o rider; verde, laranja: salas; roxo: corredor; magenta: estrangulamentos; azul
numerado: o rasto; vermelho: células perdidas.</p>
{rider_fig}

<h3>Atualizar em vez de recalcular</h3>
<p>A regra está na primeira animação de estrangulamentos: se as células livres à volta da célula ocupada formam um só grupo,
a região não se parte e o espaço passa de S a S − 1 sem flood fill; com dois ou mais grupos, reconta-se.
Medido em <code>experiments/2026-11-04-incremental-space</code>.</p>

<h2>3. Regiões medidas</h2>
<div class="scroll"><table>
  <tr><th>tamanho</th><th>regiões</th><th>salas (mediana)</th><th>estrangulamentos</th><th>largura da maior sala</th><th>com buracos</th><th>heurística ótima</th></tr>
  {bands}
</table></div>
<ul>
  <li>Até 80 células: corredores; o ótimo (provado por branch and bound) é igual ao limite das cores em
  {bound_exact} de {n_small}.</li>
  <li>A partir de 81 células: em mediana uma só sala, sem estrangulamentos.</li>
  <li>Salas com buracos: {holed} de {n_regions} regiões.</li>
</ul>
{corr_fig}

<h2>4. Enchimento</h2>
<p><b>Heurística simples:</b> a jogada cuja região restante tem o melhor limite; em empate, a vizinha com
menos vizinhas livres. Ótima provada em {optimal} de {n_regions} regiões. Os {n_greedy} riders
<code>greedy_space</code> isolados que morreram deixaram {waste_agent} células por usar; a heurística,
nas mesmas regiões, {waste_heur}.</p>
<figure>{scatter}<figcaption>Células usadas ÷ limite das cores, por região.
<span class="key" style="background:var(--agent)"></span>agente
<span class="key" style="background:var(--heur)"></span>heurística</figcaption></figure>

<h3>Pior caso, passo a passo</h3>
{player}
<p>A cabeça começa numa passagem de 4 células entre duas salas. No passo 1 as três jogadas mantêm a
região ligada e o desempate entra na passagem; no passo {bad_error} qualquer jogada separa as salas e
perdem-se {bad_lost} células. Como a passagem tem 4 células de altura, nenhuma célula sozinha é um
estrangulamento.</p>

<p><b>A olhar 2 jogadas à frente</b> (cada jogada avaliada pelo melhor limite depois de mais duas jogadas,
~1 ms por jogada): {bad_ahead} de {bad_bound} nesta região. Em todas, a falta até ao limite desce de
{short1} para {short2} células e o ótimo provado sobe para {optimal2}; em {n_worse2} regiões fica até
{worse2_max} células pior.</p>

<h3>Avaliar pelo espaço utilizável</h3>
<p>As 2 jogadas à frente avaliam cada jogada por "jogadas feitas + limite das cores do que resta". O limite
das cores conta todos os becos como utilizáveis, mas um caminho só acaba num: a antevisão recusa sacrificar
células que já estavam perdidas. Avaliar com o <b>limite da árvore de salas</b> (a melhor cadeia de blocos,
cada bloco no máximo o seu limite das cores) corrige isso.</p>
<p>Nas {tree_n} regiões até 2000 células: a falta até ao limite desce de {tree_short_colour} para
<b>{tree_short_tree}</b> células; melhor em {tree_better} regiões, pior em {tree_worse}; ~{tree_ms} ms por
jogada. Na região de 73 células chega ao ótimo provado (68).</p>

<p>A perda depende da forma da região. Células perdidas face ao limite das cores, em regiões simples (sem
estrangulamentos, uma sala, sem buracos) e nas outras, regiões com 20+ células:</p>
<div class="scroll"><table>
  <tr><th>enchimento</th><th>regiões simples</th><th>regiões irregulares</th></tr>
  {shape_rows}
</table></div>

<h3>Prova do ótimo (branch and bound)</h3>
<p>Procura todos os caminhos, mas abandona um ramo assim que se vê que não pode bater o melhor caminho já
encontrado. Se a procura chega ao fim, o caminho é o melhor possível, provado. Com ~0,5 s por região, as
regiões em que chega ao fim:</p>
<figure>{proof_bars}<figcaption><span class="key" style="background:var(--do)"></span>a prova chega ao fim
<span class="key" style="background:var(--line)"></span>o tempo acaba antes</figcaption></figure>
<ul>
  <li>Até 500 células chega quase sempre ao fim ({proof_done} de {proof_small} regiões): o rider pode seguir o
  caminho ótimo.</li>
  <li>Quando o tempo acaba, o caminho encontrado até aí costuma ser pior do que 2 jogadas à frente
  ({proof_cut_worse} de {proof_cut} regiões).</li>
  <li>Por isso: seguir a prova quando chega ao fim; senão, 2 jogadas à frente.</li>
</ul>

<h2>5. Efeito na classificação</h2>
<p>Depois do isolamento cada rider morre no turno do isolamento + células cheias + 1, e a classificação é
a ordem desses turnos. Para os {rank_n} riders <code>greedy_space</code> isolados que morreram, com os
outros iguais:</p>
<div class="scroll"><table>
  <tr><th>enchimento</th><th>ganho médio (lugares)</th><th>IC 95%</th><th>ganham ≥ 1 lugar</th><th>perdem</th></tr>
  <tr><td>2 jogadas à frente</td><td>{rank_look}</td><td>{rank_lo} a {rank_hi}</td><td>{rank_gain1}</td><td>{rank_lose}</td></tr>
  <tr><td>perfeito (até ao limite)</td><td>{rank_perf}</td><td>{rank_plo} a {rank_phi}</td><td>{rank_pgain1}</td><td>{rank_plose}</td></tr>
</table></div>
{timeline}
<p>Com os outros riders isolados a encher na perfeição, o resultado é o mesmo. Nestes jogos, um
enchimento melhor do que 2 jogadas à frente não muda nenhuma classificação.</p>

<h2>6. Consequências para o treino</h2>
<p>O enchimento faz parte do ambiente em que uma rede treina: o valor que ela aprende para uma forma inclui
o que o enchimento faz depois.</p>

<h3>Um enchimento fraco penaliza as formas irregulares</h3>
<p>Parte do limite das cores usada, em regiões simples e irregulares (regiões com 20+ células):</p>
<figure>{bias_chart}<figcaption><span class="key" style="background:var(--do)"></span>regiões simples
<span class="key" style="background:var(--agent)"></span>regiões irregulares (estrangulamentos, várias salas ou buracos)</figcaption></figure>
<p>Duas regiões de jogos simulados em que metade dos riders vagueia (segue em frente e vira ao acaso,
<code>wander.py</code>) e a outra metade é <code>greedy_space</code>: as paredes são rastos e a cabeça está na
ponta do próprio rasto. Uma irregular e maior ({a_size} células, com braços e recantos à volta de rastos) e
uma regular e mais pequena ({b_size} células). À esquerda o enchimento fraco (heurística simples), à direita
o bom (2 jogadas à frente, árvore de salas); a mesma escala nas quatro:</p>
{bias_player}
<ul>
  <li>Enchimento fraco: irregular {a_weak}, regular {b_weak}. A região maior parece <b>pior</b>.</li>
  <li>Enchimento bom: irregular {a_good}, regular {b_good}. A região maior é <b>melhor</b>.</li>
</ul>
<p>Uma rede treinada com o enchimento fraco aprenderia a preferir a região mais pequena.</p>
<p class="note"><span class="key" style="background:var(--free)"></span>ainda alcançável
<span class="key" style="background:var(--path)"></span>percorrida
<span class="key" style="background:var(--lost)"></span>perdida
<span class="key" style="background:var(--trail)"></span>rasto</p>
<p>Por isso: treinar com o melhor enchimento disponível, e com o mesmo com que o agente joga.</p>

<h3>O limite das cores não é o resultado</h3>
<p>Ao parar o self-play na separação, o resultado tem de vir do enchimento real. O limite é otimista
precisamente nas formas irregulares:</p>
{bound_anim}

<p>Para confirmar: treinar a mesma rede com um enchimento fraco e com o bom, e comparar as formas que
prefere e a classificação.</p>

<h2>7. Porquê um solver no fim do jogo</h2>
<p>Separado em três: o que está provado (vale sempre), o que está medido (vale nestes jogos) e o que está
por testar (não se sabe).</p>

<h3>Provado</h3>
<ul>
  <li><b>O solver sabe quando acertou; uma rede não.</b> Quando o enchimento chega ao limite das cores, ou a
  prova termina, o resultado está certificado. A resposta de uma rede só se pode verificar correndo esse mesmo
  limite ou essa prova. Isto vale seja qual for a entrada da rede.</li>
  <li><b>Se a rede vir só uma janela à volta da cabeça</b> (de qualquer tamanho que não mostre a região
  inteira), não consegue encher bem todas as regiões. Constrói-se um par de regiões iguais dentro da janela e
  diferentes fora, em que o melhor caminho começa em sentidos opostos: uma política que só vê a janela faz a
  mesma jogada nas duas e erra numa. Verificado com a janela do próprio motor e com o ótimo provado. Ainda
  não está decidido se usamos uma janela, o tabuleiro inteiro ou outra coisa; isto só se aplica no primeiro
  caso.</li>
</ul>
<div class="scroll"><table>
  <tr><th>janela</th><th>iguais em A e B, ótimos provados</th><th>ótimo</th><th>1.ª jogada A / B</th><th>com a 1.ª jogada errada</th></tr>
  {window_rows}
</table></div>
{window_fig}
<p class="note">Construídas para a prova: a cabeça chega pelo próprio rasto, de cima, a um corredor que atravessa a
janela; fora dela, o corredor acaba numa sala grande de um lado e num bolso do outro. O tamanho da janela que
vamos usar ainda não está decidido; o par constrói-se para qualquer tamanho que caiba no tabuleiro.</p>

<h3>Medido nestes jogos</h3>
<ul>
  <li>{share} de cada jogo (mediana) acontece depois de todos os riders estarem isolados.</li>
  <li>O solver (2 jogadas à frente, árvore de salas) perde 0,2% em regiões irregulares, a ~{tree_ms} ms por
  jogada; a prova do ótimo termina em {proof_done} de {proof_small} regiões até 500 células.</li>
  <li>Na classificação: +{rank_look_abs} lugares com a antevisão; um enchimento perfeito não ganha mais.</li>
  <li>Um enchimento fraco penaliza as formas irregulares (secção 6).</li>
</ul>

<h3>Por testar</h3>
<ul>
  <li><b>Se uma rede que vê o tabuleiro inteiro aprende a encher tão bem como o solver.</b> Nada do que está
  provado aqui o exclui. Encontrar o caminho mais longo é NP-difícil em grelhas de tamanho arbitrário, mas o
  tabuleiro tem tamanho fixo, por isso isso não diz nada sobre uma rede concreta. Teste: treinar uma rede só
  para encher (a imitar o solver ou por reforço), com a entrada que escolhermos, corrê-la nestas regiões e
  comparar com o limite das cores e com o solver. Um mapa reduzido do tabuleiro perde pormenores (uma abertura
  de uma célula numa parede) e provavelmente pode ser enganado como a janela, mas não construí esse exemplo.</li>
  <li><b>Se o efeito na classificação cresce entre agentes bons.</b> Teste: <code>rank_effect.py</code> com
  regiões de jogos de agentes melhores.</li>
  <li><b>Se treinar com o solver no ambiente muda as formas que a rede prefere.</b> Teste: a mesma rede
  treinada com o enchimento fraco e com o bom.</li>
</ul>

<h2>8. Limites</h2>
<ul>
  <li>Agentes fracos e 10 jogos: tamanhos, formas e efeitos podem ser outros com agentes melhores.</li>
  <li>Riders vivos no fim do jogo ficam fora das contas do agente e da classificação.</li>
  <li>Abaixo do limite das cores não quer dizer abaixo do ótimo: o limite pode ser inatingível.</li>
  <li>O ótimo só está provado em regiões até 80 células (branch and bound).</li>
</ul>

<h2>Reproduzir</h2>
<pre>cd experiments/2026-11-04-rooms-and-solver
python harvest.py && python fill.py && python report.py
python rank_effect.py   # a tabela da secção 5</pre>

</main>
{anim_js}
</body>
</html>
"""


if __name__ == "__main__":
    main()
