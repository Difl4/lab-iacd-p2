"""A step-through view of one real game with any number of cell maps per turn: what a model (or a search) thinks at
each moment, drawn over the board as it stands. The same view as the opponent-model and root-prior pages
(2026-11-12-opponent-model, 2026-11-20-root-prior), for any model.

A recorder builds, for every turn it looked at, a dict {layer key: [(cell, level), ...]} with level 1..LEVELS (8),
and a short HTML line for the turn. `figure` packs it into the page:

    from experiments.mapview import figure, MAPVIEW_CSS, MAPVIEW_JS, levels_of, save, load
    save("results/view_X", game, keys, turns)            # the recorder
    html = MAPVIEW_CSS + figure(*load("results/view_X")[:1], layers, load(...)[1], caption=...) + MAPVIEW_JS

game    dict(n=size, starts=[(row, col, heading)], moves=[[move per seat] per turn], colour={seat: css colour},
        names={seat: label}, subject=seat or None)  # moves as tron.optimized.rules.nb_step takes them
layers  [(key, label, css colour, style)]  style "fill" (a heat over cells) or "dot" (a small mark: what happened)
turns   {turn index: dict(maps={key: [(cell, level)]}, note=html)}  turns not present show the board only

Cells are packed as in search_record.py (groups [level, count, first cell, gaps...], uint16, gzipped, base64).
"""
import base64
import gzip
import json

import numpy as np

LEVELS = 8


def levels_of(values, top=None, floor=0.01, log=False):
    """A flat map (n*n values >= 0) as [(cell, level 1..8)]: cells with value >= floor * top; linear in value/top, or
    log-scaled when `log` (counts)."""
    v = np.asarray(values, np.float64).ravel()
    top = float(v.max()) if top is None else float(top)
    if top <= 0:
        return []
    keep = np.flatnonzero(v >= floor * top)
    if log:
        lv = np.ceil(np.log1p(v[keep]) / np.log1p(top) * LEVELS)
    else:
        lv = np.ceil(v[keep] / top * LEVELS)
    lv = np.clip(lv, 1, LEVELS).astype(int)
    return [(int(c), int(x)) for c, x in zip(keep, lv)]


def _pack(cells, stream):
    start = len(stream)
    by = {}
    for c, lv in cells:
        by.setdefault(int(lv), []).append(int(c))
    for lv in sorted(by):
        cs = sorted(by[lv])
        for i in range(0, len(cs), 60000):                 # a group's count fits uint16
            part = cs[i:i + 60000]
            stream += [lv, len(part), part[0]] + [b - a for a, b in zip(part, part[1:])]
    return [start, len(stream) - start]


def _replay(game):
    from tron.optimized.rules import nb_step
    n = game["n"]
    starts = np.asarray(game["starts"], np.int64)
    heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = np.ascontiguousarray(starts[:, 2], np.int8)
    board = np.zeros((n, n), np.uint8)
    board[heads[:, 0], heads[:, 1]] = 1
    alive = np.ones(len(heads), np.bool_)
    death = np.full(len(heads), -1, np.int32)
    out = []
    for t, row in enumerate(game["moves"]):
        if alive.sum() == 0:
            break
        before = alive.copy()
        nb_step(board, heads, heading, alive, death, t, np.asarray(row, np.int32))
        out.append(dict(enter=[[int(heads[i, 0]) * n + int(heads[i, 1]), int(i)] for i in np.flatnonzero(alive)],
                        died=[int(i) for i in np.flatnonzero(before & ~alive)]))
    return out


def save(base, game, keys, turns):
    """A recording as base.json (the game, the notes) + base.npz (the maps, packed): small enough for the repo."""
    from pathlib import Path
    base = Path(base)
    stream, index = [], []
    for t, u in sorted(turns.items()):
        for j, k in enumerate(keys):
            off, length = _pack(u["maps"].get(k, []), stream)
            index.append([t, j, off, length])
    head = dict(game=game, keys=list(keys), notes={str(t): u.get("note", "") for t, u in turns.items()})
    base.with_suffix(".json").write_text(json.dumps(head, separators=(",", ":")))
    np.savez_compressed(base.with_suffix(".npz"), stream=np.asarray(stream, np.uint16), index=np.asarray(index, np.int32))


def load(base):
    """save()'s recording back as (game, turns), the maps unpacked to [(cell, level)]."""
    from pathlib import Path
    base = Path(base)
    head = json.loads(base.with_suffix(".json").read_text())
    with np.load(base.with_suffix(".npz")) as z:
        stream, index = z["stream"].astype(np.int64), z["index"]
    turns = {int(t): dict(maps={}, note=v) for t, v in head["notes"].items()}
    for t, j, off, length in index.tolist():
        out, i, end = [], off, off + length
        while i < end:
            lv, k = int(stream[i]), int(stream[i + 1])
            cs = np.cumsum(stream[i + 2:i + 2 + k])
            out += [(int(c), lv) for c in cs]
            i += 2 + k
        turns[t]["maps"][head["keys"][j]] = out
    game = head["game"]
    game["colour"] = {int(k): v for k, v in game["colour"].items()}
    game["names"] = {int(k): v for k, v in game.get("names", {}).items()}
    return game, turns


def figure(game, layers, turns, caption="", last=None):
    """The figure for one game (see the module docstring). `last` cuts the replay at that turn."""
    n = game["n"]
    steps = _replay(game)
    if last is not None:
        steps = steps[:last]
    stream, per = [], []
    for t in range(len(steps)):
        u = turns.get(t)
        if not u:
            per.append(None)
            continue
        per.append(dict(maps={k: _pack(u["maps"].get(k, []), stream) for k, *_ in layers}, note=u.get("note", "")))
    data = dict(n=n, starts=[int(r) * n + int(c) for r, c, _ in game["starts"]], steps=steps, per=per,
                colour={str(k): v for k, v in game["colour"].items()},
                names={str(k): v for k, v in game.get("names", {}).items()},
                subject=game.get("subject"), levels=LEVELS,
                layers=[dict(key=k, label=l, colour=c, style=s) for k, l, c, s in layers])
    packed = base64.b64encode(gzip.compress(np.asarray(stream, np.uint16).astype("<u2").tobytes(), 9)).decode()
    boxes = "".join(f'<label><input type="checkbox" value="{k}" checked> <span class="key" style="background:{c}"></span>'
                    f'{l}</label>' for k, l, c, _ in layers)
    return (f'<figure class="mapview" tabindex="0"><div class="layers">{boxes}</div>'
            '<div class="bar"><button type="button" class="prev">◀ turno anterior</button>'
            '<button type="button" class="next">turno seguinte ▶</button>'
            '<button type="button" class="play">▶ jogar</button>'
            '<select aria-label="velocidade"><option value="300">lento</option><option value="110" selected>normal</option>'
            '<option value="35">rápido</option></select>'
            '<input type="range" min="0" value="0" aria-label="turno"></div>'
            '<canvas aria-label="o tabuleiro e os mapas do modelo"></canvas><p class="turninfo"></p><div class="note"></div>'
            f'<figcaption>{caption}</figcaption>'
            f'<script type="application/json" class="data">{json.dumps(data, separators=(",", ":"))}</script>'
            f'<script type="application/octet-stream" class="pack">{packed}</script></figure>')


MAPVIEW_CSS = """<style>
figure.mapview{margin:18px 0}
figure.mapview canvas{width:100%;max-width:768px;image-rendering:pixelated;border:1px solid var(--line);display:block}
figure.mapview .layers{display:flex;flex-wrap:wrap;gap:4px 16px;margin:4px 0;font-size:14px}
figure.mapview .bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:6px 0}
figure.mapview .bar input[type=range]{flex:1;min-width:160px}
figure.mapview .key{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:4px;vertical-align:-1px}
figure.mapview .turninfo{font-size:14px;margin:4px 0}
figure.mapview .note{font-size:14px;min-height:1.4em}
figure.mapview .note table{border-collapse:collapse;font-size:13px}
figure.mapview .note td,figure.mapview .note th{padding:2px 8px;text-align:right}
</style>"""

MAPVIEW_JS = """<script>
document.addEventListener("DOMContentLoaded", () => {
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const col = c => c.startsWith("var(") ? css(c.slice(4, -1)) : c;
  document.querySelectorAll("figure.mapview").forEach(async fig => {
    const d = JSON.parse(fig.querySelector("script.data").textContent);
    const info = fig.querySelector(".turninfo"), note = fig.querySelector(".note");
    if (typeof DecompressionStream === "undefined") { info.textContent = "Este browser não descomprime gzip: os mapas não se podem mostrar."; return; }
    const bin = Uint8Array.from(atob(fig.querySelector("script.pack").textContent.trim()), ch => ch.charCodeAt(0));
    const stream = new Uint16Array(await new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
    function cells([off, len], f) {
      let i = off; const end = off + len;
      while (i < end) {
        const lv = stream[i], k = stream[i + 1]; let c = stream[i + 2]; f(c, lv);
        for (let j = 1; j < k; j++) { c += stream[i + 2 + j]; f(c, lv); }
        i += 2 + k;
      }
    }
    const n = d.n, S = 6, T = d.steps.length;
    const cv = fig.querySelector("canvas"), g = cv.getContext("2d");
    cv.width = cv.height = n * S;
    const slider = fig.querySelector("input[type=range]"), playBtn = fig.querySelector(".play");
    slider.max = T - 1;
    const on = Object.fromEntries(d.layers.map(l => [l.key, true]));
    fig.querySelectorAll(".layers input").forEach(b => b.addEventListener("change", () => { on[b.value] = b.checked; draw(); }));
    const entered = new Int32Array(n * n).fill(1 << 30), by = new Int16Array(n * n).fill(-1);
    d.starts.forEach((c, s) => { entered[c] = 0; by[c] = s; });
    d.steps.forEach((st, t) => st.enter.forEach(([c, s]) => { if (entered[c] > t + 1) { entered[c] = t + 1; by[c] = s; } }));
    const heads = []; let now = d.starts.map((c, s) => [c, s]);
    for (let t = 0; t < T; t++) {
      heads.push(now);
      const moved = new Map(d.steps[t].enter.map(([c, s]) => [s, c]));
      now = now.filter(([c, s]) => !d.steps[t].died.includes(s)).map(([c, s]) => [moved.has(s) ? moved.get(s) : c, s]);
    }
    let t = 0, timer = null;
    function draw() {
      g.fillStyle = css("--free"); g.fillRect(0, 0, n * S, n * S);
      for (let c = 0; c < n * n; c++) {
        if (entered[c] > t) continue;
        const r = Math.floor(c / n), k = c % n, s = by[c];
        g.fillStyle = css("--trail"); g.fillRect(k * S, r * S, S, S);
        g.globalAlpha = 0.45; g.fillStyle = col(d.colour[s] || "#888"); g.fillRect(k * S, r * S, S, S); g.globalAlpha = 1;
      }
      const u = d.per[t];
      if (u) for (const l of d.layers) {
        if (!on[l.key] || !u.maps[l.key]) continue;
        g.fillStyle = col(l.colour);
        cells(u.maps[l.key], (c, lv) => {
          const x = (c % n) * S, y = Math.floor(c / n) * S;
          if (l.style === "dot") { g.globalAlpha = 1; g.fillRect(x + 1.5, y + 1.5, S - 3, S - 3); }
          else { g.globalAlpha = 0.12 + 0.83 * lv / d.levels; g.fillRect(x, y, S, S); }
        });
      }
      g.globalAlpha = 1;
      heads[t].forEach(([c, s]) => {
        const r = Math.floor(c / n), k = c % n;
        g.fillStyle = col(d.colour[s] || "#888"); g.fillRect(k * S - 2, r * S - 2, S + 4, S + 4);
        g.strokeStyle = css("--fg"); g.lineWidth = 1; g.strokeRect(k * S - 2, r * S - 2, S + 4, S + 4);
        if (d.subject !== null && s === d.subject) { g.lineWidth = 3; g.strokeRect(k * S - 6, r * S - 6, S + 12, S + 12); }
      });
      slider.value = t;
      info.textContent = `turno ${t + 1} de ${T}` + (u ? "" : " · (sem mapas neste turno)");
      note.innerHTML = u ? u.note : "";
    }
    const go = k => { t = Math.max(0, Math.min(T - 1, k)); draw(); };
    fig.querySelector(".prev").addEventListener("click", () => go(t - 1));
    fig.querySelector(".next").addEventListener("click", () => go(t + 1));
    slider.addEventListener("input", () => go(+slider.value));
    const speed = fig.querySelector("select");
    function stop() { clearInterval(timer); timer = null; playBtn.textContent = "▶ jogar"; }
    playBtn.addEventListener("click", () => {
      if (timer) return stop();
      if (t >= T - 1) t = 0;
      playBtn.textContent = "⏸ parar";
      timer = setInterval(() => { if (t >= T - 1) return stop(); go(t + 1); }, +speed.value);
    });
    fig.addEventListener("keydown", e => { if (e.key === "ArrowRight") go(t + 1); if (e.key === "ArrowLeft") go(t - 1); });
    const first = d.per.findIndex(x => x);
    go(first < 0 ? 0 : first);
  });
});
</script>"""

MAPVIEW_ASSETS = MAPVIEW_CSS + MAPVIEW_JS
