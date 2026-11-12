"""Real games as animations in the experiment reports: a stored game's moves replayed on a canvas, cropped to the
part of the torus that matters, with a turn slider and a note per turn. `page()` wraps a report in the style of
experiments/2026-11-04-rooms-and-solver/report.html; `player()` adds one game; one script plays them all.

    from experiments.gameview import frames, moves_from_record, page, player
    data = frames(seed, moves, 128, first=300, last=420)        # moves: (turns, riders), 0 F, 1 L, 2 R
    html = page("Título", "linha de contexto", body + player(data, crop=(r0, c0, 48, 48), colours={3: "us"}))
"""

import html
import json

import numpy as np

CODES = {"F": 0, "L": 1, "R": 2}


def moves_from_record(record):
    """(turns, riders) int8 moves from a record's move strings (tron.record, tron.evaluate --out); "-" (not playing)
    and "?" (illegal) become forward, which the replay ignores for riders already dead."""
    rows = record["moves"]
    out = np.zeros((len(rows), len(rows[0]) if rows else 0), np.int8)
    for t, row in enumerate(rows):
        out[t] = [CODES.get(ch, 0) for ch in row]
    return out


def frames(seed, moves, size, obstacles=None, first=0, last=None, start=None):
    """The game `seed` that played `moves`, as the player's data: the board at turn `first` (each occupied cell with
    the rider that entered it; -2 an obstacle), then per turn up to `last` the cell each living rider entered and who
    died. `start` = (heads (R, 2), heading (R,)) replaces the engine's seeded starts (games from another server).
    Cells are row * size + col."""
    from tron.encoding import from_game
    from tron.engine import TronGame
    from tron.optimized.rules import nb_step
    moves = np.asarray(moves)
    last = len(moves) if last is None else min(last, len(moves))
    if start is None:
        board, heads, heading, alive, death = from_game(TronGame(n_riders=moves.shape[1], size=size, seed=seed))
    else:
        heads = np.asarray(start[0], np.int32).copy()
        heading = np.asarray(start[1], np.int8).copy()
        alive = np.ones(len(heads), np.bool_)
        death = np.full(len(heads), -1, np.int32)
        board = np.zeros((size, size), np.uint8)
        board[heads[:, 0], heads[:, 1]] = 1
    owner = np.full(size * size, -1, np.int64)
    if obstacles is not None:
        board |= np.asarray(obstacles).astype(board.dtype)
        owner[np.flatnonzero(np.asarray(obstacles).ravel())] = -2
    begin = [int(r) * size + int(c) for r, c in heads]
    for i, x in enumerate(begin):
        owner[x] = i
    base, steps = None, []
    for turn in range(last):
        if turn == first:
            base = [[int(x), int(owner[x])] for x in np.flatnonzero(owner != -1)]
        was = alive.copy()
        nb_step(board, heads, heading, alive, death, turn, moves[turn].astype(np.int32))
        if turn < first:
            for i in np.flatnonzero(was):
                x = int(heads[i, 0]) * size + int(heads[i, 1])
                owner[x] = i if owner[x] == -1 else owner[x]
            continue
        cells = []
        for i in np.flatnonzero(was):
            x = int(heads[i, 0]) * size + int(heads[i, 1])
            owner[x] = i if owner[x] == -1 else owner[x]
            cells += [int(i), x]
        steps.append({"cells": cells, "dead": [int(i) for i in np.flatnonzero(was & ~alive)]})
    if base is None:
        base = [[int(x), int(owner[x])] for x in np.flatnonzero(owner != -1)]
    return {"n": size, "first": min(first, last), "start": begin, "riders": len(begin), "base": base, "steps": steps}


def player(data, crop=None, colours=None, notes=None, scale=None, tick_ms=60, per_tick=1, caption="", events=None):
    """One game for the page: `crop` (row, col, height, width) on the torus, default the whole board; `colours`
    {rider: "us" | "them" | "ally" | "k1".."k5" | a CSS colour}, every other rider grey; `notes` {turn: text} shown from that turn
    on; `per_tick` turns per frame while playing. `events`: the moments to see, each {"turn", "label", and cell lists
    "bad" (outlined red), "good" (outlined green), "focus" (outlined blue), "area" (tinted)}: drawn on the board from
    that turn for "span" turns (default 40), playing pauses on it, and a button jumps to it."""
    n = data["n"]
    crop = crop or (0, 0, n, n)
    zoomed = list(crop) != [0, 0, n, n]
    width = 384 if zoomed else 520                    # side by side: the whole board and the zoom
    scale = scale or max(2, min(12, width // max(crop[2], crop[3])))
    cfg = {"crop": list(crop), "scale": scale, "ms": tick_ms, "per": per_tick, "zoomed": zoomed,
           "full_scale": max(2, min(12, width // n)),
           "colours": {str(k): v for k, v in (colours or {}).items()},
           "notes": {str(k): v for k, v in (notes or {}).items()},
           "events": sorted(events or [], key=lambda e: e["turn"])}
    views = ('<div class="g-views"><div><canvas class="g-full"></canvas><span>o tabuleiro inteiro; a tracejado, a janela ampliada</span></div>'
             f'<div><canvas class="g-zoom"></canvas><span>a janela ampliada ({crop[3]}×{crop[2]} de {n}×{n})</span></div></div>'
             if zoomed else '<div class="g-views"><div><canvas class="g-zoom"></canvas></div></div>')
    return (f'<figure class="game"><div class="g-event" hidden></div>{views}<div class="anim-controls"><button type="button" class="g-play">▶</button>'
            f'<button type="button" class="g-back">◀</button><button type="button" class="g-fwd">▶|</button>'
            f'<input type="range" class="g-step" min="0" value="0" aria-label="turno">'
            f'<span class="g-turn"></span></div>'
            f'<div class="g-jumps"></div><p class="g-note"></p><p class="g-torus">O tabuleiro é um toro: quem sai por um lado '
            f'entra pelo lado oposto.</p>'
            + (f"<figcaption>{caption}</figcaption>" if caption else "")
            + f'<script type="application/json">{json.dumps({"game": data, "cfg": cfg}, separators=(",", ":"))}</script></figure>')


PLAYER_JS = """<script>
(() => {
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const NAMED = {us: "--us", them: "--them", ally: "--ally", k1: "--k1", k2: "--k2", k3: "--k3", k4: "--k4", k5: "--k5"};
  document.querySelectorAll("figure.game").forEach(el => {
    const {game, cfg} = JSON.parse(el.querySelector("script").textContent);
    const n = game.n, zoom = cfg.crop;
    const views = [];
    const add = (sel, crop, scale) => {
      const cv = el.querySelector(sel); if (!cv) return;
      cv.width = crop[3] * scale; cv.height = crop[2] * scale; cv.style.maxWidth = "100%"; cv.style.height = "auto";
      views.push({cv, ctx: cv.getContext("2d"), crop, s: scale, full: sel === ".g-full"});
    };
    add(".g-full", [0, 0, n, n], cfg.full_scale);
    add(".g-zoom", zoom, cfg.scale);
    const slider = el.querySelector(".g-step"), label = el.querySelector(".g-turn"), note = el.querySelector(".g-note");
    const play = el.querySelector(".g-play"), banner = el.querySelector(".g-event"), jumps = el.querySelector(".g-jumps");
    slider.max = game.steps.length;
    let hold = null;
    const notes = Object.entries(cfg.notes).map(([t, x]) => [Number(t), x]).sort((a, b) => a[0] - b[0]);
    let k = 0, timer = null;
    const colour = who => {
      if (who === -2) return css("--wall");
      const c = cfg.colours[String(who)];
      if (!c) return css("--trail");
      return NAMED[c] ? css(NAMED[c]) : c;
    };
    const pos = (v, idx) => {
      const [r0, c0, h, w] = v.crop;
      const r = (Math.floor(idx / n) - r0 + n) % n, c = (idx % n - c0 + n) % n;
      return r < h && c < w ? [r, c] : null;
    };
    const cell = (v, idx, fill, big) => {
      const p = pos(v, idx); if (!p) return;
      v.ctx.fillStyle = fill;
      const pad = big ? -Math.max(1, v.s * .25) : 0;
      v.ctx.fillRect(p[1] * v.s + pad, p[0] * v.s + pad, v.s - 2 * pad, v.s - 2 * pad);
    };
    const drawView = (v, turn) => {
      const ctx = v.ctx, s = v.s;
      ctx.fillStyle = css("--free"); ctx.fillRect(0, 0, v.cv.width, v.cv.height);
      const heads = {}, dead = new Set();
      game.start.forEach((idx, who) => { heads[who] = idx; });
      game.base.forEach(([idx, who]) => cell(v, idx, colour(who)));
      for (let t = 0; t < k; t++) {
        const st = game.steps[t];
        for (let j = 0; j < st.cells.length; j += 2) { cell(v, st.cells[j + 1], colour(st.cells[j])); heads[st.cells[j]] = st.cells[j + 1]; }
        st.dead.forEach(d => dead.add(d));
      }
      Object.entries(heads).forEach(([who, idx]) => {
        if (!dead.has(Number(who))) cell(v, idx, cfg.colours[who] ? css("--fg") : css("--muted"), true);
      });
      let active = null;
      cfg.events.forEach(e => {
        if (turn < e.turn || turn >= e.turn + (e.span || 40)) return;
        active = e;
        ctx.globalAlpha = .38;
        (e.area || []).forEach(idx => cell(v, idx, css("--accent")));
        ctx.globalAlpha = 1;
        const lw = Math.max(1.5, s * .28);
        [["bad", "--no"], ["good", "--do"], ["focus", "--accent"]].forEach(([kind, col]) => (e[kind] || []).forEach(idx => {
          const p = pos(v, idx); if (!p) return;
          ctx.strokeStyle = css(col); ctx.lineWidth = lw;
          ctx.strokeRect(p[1] * s - lw, p[0] * s - lw, s + 2 * lw, s + 2 * lw);
          ctx.beginPath(); ctx.arc(p[1] * s + s / 2, p[0] * s + s / 2, Math.max(8, s * 2.2), 0, 2 * Math.PI); ctx.lineWidth = lw * .7; ctx.stroke();
        }));
      });
      if (v.full && cfg.zoomed) {                    // where the zoom window sits (it may wrap around the torus)
        ctx.setLineDash([5, 3]); ctx.strokeStyle = css("--accent"); ctx.lineWidth = 2;
        for (const dr of [0, -n]) for (const dc of [0, -n])
          ctx.strokeRect((zoom[1] + dc) * s, (zoom[0] + dr) * s, zoom[3] * s, zoom[2] * s);
        ctx.setLineDash([]);
      }
      return active;
    };
    const draw = () => {
      const turn = game.first + k;
      let active = null;
      views.forEach(v => { active = drawView(v, turn) || active; });
      banner.hidden = !active; banner.textContent = active ? `turno ${active.turn}: ${active.label}` : "";
      label.textContent = `turno ${turn}`; slider.value = k;
      const shown = notes.filter(([t]) => t <= turn).pop();
      note.textContent = shown ? shown[1] : "";
    };
    const stop = () => { clearInterval(timer); clearTimeout(hold); timer = null; hold = null; play.textContent = "▶"; };
    const at = t => Math.max(0, Math.min(game.steps.length, t - game.first));
    slider.oninput = () => { stop(); k = Number(slider.value); draw(); };
    play.onclick = () => {
      if (timer) return stop();
      if (k >= game.steps.length) k = 0;
      play.textContent = "❚❚";
      const tick = () => {
        if (k >= game.steps.length) return stop();
        const next = Math.min(game.steps.length, k + cfg.per);
        const ev = cfg.events.find(e => at(e.turn) > k && at(e.turn) <= next);
        k = ev ? at(ev.turn) : next; draw();
        if (ev) {                                   // pause on the moment, then go on
          clearInterval(timer);
          hold = setTimeout(() => { hold = null; if (play.textContent === "❚❚") timer = setInterval(tick, cfg.ms); }, 1800);
        }
      };
      timer = setInterval(tick, cfg.ms);
    };
    cfg.events.forEach(e => {
      const b = document.createElement("button"); b.type = "button"; b.textContent = `ir para: ${e.short || e.label}`;
      b.onclick = () => { stop(); k = at(e.turn); draw(); };
      jumps.appendChild(b);
    });
    el.querySelector(".g-back").onclick = () => { stop(); k = Math.max(0, k - 1); draw(); };
    el.querySelector(".g-fwd").onclick = () => { stop(); k = Math.min(game.steps.length, k + 1); draw(); };
    draw();
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  });
})();
</script>"""

STYLE = """<style>
  :root {
    --bg: #fbfaf8; --fg: #1d1d1b; --muted: #5f5e5a; --line: #e3e1dc; --card: #ffffff; --accent: #2f6fd6;
    --do: #1f7a3d; --do-bg: #e5f4e4; --no: #a2322b; --no-bg: #fbebeb; --code-bg: #f0efec;
    --trail: #b9b6ae; --free: #f1efea; --wall: #3c3c40; --us: #c99a06; --them: #e2543f; --ally: #2f9e5b;
    --k1: #2f6fd6; --k2: #138d90; --k3: #c43f8e; --k4: #8a4fc4; --k5: #7a4a2a;
  }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      --bg: #1b1b1a; --fg: #ecebe7; --muted: #a9a7a1; --line: #353431; --card: #232321; --accent: #7aa7f0;
      --do: #8fd19e; --do-bg: #1f3324; --no: #f0a39d; --no-bg: #3d2220; --code-bg: #2d2c2a;
      --trail: #5a5955; --free: #2a2927; --wall: #9a9a9f; --us: #f2c230; --them: #f0866f; --ally: #7fd19a;
      --k1: #7aa7f0; --k2: #5cc8c8; --k3: #f08cc0; --k4: #c99be0; --k5: #b07a55;
    }
  }
  :root[data-theme="dark"] {
    --bg: #1b1b1a; --fg: #ecebe7; --muted: #a9a7a1; --line: #353431; --card: #232321; --accent: #7aa7f0;
    --do: #8fd19e; --do-bg: #1f3324; --no: #f0a39d; --no-bg: #3d2220; --code-bg: #2d2c2a;
    --trail: #5a5955; --free: #2a2927; --wall: #9a9a9f; --us: #f2c230; --them: #f0866f; --ally: #7fd19a;
    --k1: #7aa7f0; --k2: #5cc8c8; --k3: #f08cc0; --k4: #c99be0; --k5: #b07a55;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--fg);
         font: 16px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  main { max-width: 820px; margin: 0 auto; padding: 32px 16px 64px; }
  h1 { font-size: 1.7rem; line-height: 1.25; margin: 0 0 4px; }
  .meta { color: var(--muted); font-size: .9rem; margin-bottom: 28px; }
  h2 { font-size: 1.2rem; margin: 40px 0 10px; padding-top: 16px; border-top: 1px solid var(--line); }
  h3 { font-size: 1.02rem; margin: 22px 0 6px; }
  p { margin: 8px 0; }
  code { background: var(--code-bg); padding: 1px 5px; border-radius: 4px; font-size: .88em;
         font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace; overflow-wrap: anywhere; }
  ul, ol { padding-left: 22px; margin: 8px 0; }
  li { margin: 6px 0; }
  .scroll { overflow-x: auto; margin: 12px 0; border: 1px solid var(--line); border-radius: 8px; background: var(--card); }
  table { border-collapse: collapse; width: 100%; font-size: .93rem; min-width: 560px; }
  th, td { text-align: left; vertical-align: top; padding: 9px 12px; border-bottom: 1px solid var(--line); }
  th { font-weight: 600; color: var(--muted); font-size: .82rem; text-transform: uppercase; letter-spacing: .03em; }
  tr:last-child td { border-bottom: none; }
  .do { color: var(--do); } .no { color: var(--no); }
  .box { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; margin: 14px 0; }
  figure.game { margin: 16px 0; background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 12px; }
  figure.game canvas { display: block; margin: 0 auto; image-rendering: pixelated; border-radius: 4px; border: 1px solid var(--line); }
  figure.game figcaption { color: var(--muted); font-size: .88rem; margin-top: 6px; }
  .g-note { min-height: 1.5em; font-size: .93rem; margin: 6px 0 0; }
  .g-torus { color: var(--muted); font-size: .8rem; margin: 2px 0 0; }
  .g-views { display: flex; gap: 10px; justify-content: center; flex-wrap: wrap; }
  .g-views > div { display: flex; flex-direction: column; align-items: center; gap: 4px; flex: 1 1 300px; max-width: 384px; }
  .g-views span { color: var(--muted); font-size: .78rem; text-align: center; }
  .g-event { background: var(--no-bg); color: var(--no); border: 1px solid var(--no); border-radius: 6px; font-weight: 600;
             font-size: .92rem; padding: 6px 10px; margin-bottom: 8px; }
  .g-jumps { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 6px; }
  .g-jumps button { border: 1px solid var(--line); background: var(--card); color: var(--accent); border-radius: 6px;
                    padding: 2px 8px; cursor: pointer; font-size: .82rem; }
  .anim-controls { display: flex; align-items: center; gap: 8px; margin-top: 10px; flex-wrap: wrap; }
  .anim-controls button { border: 1px solid var(--line); background: var(--bg); color: var(--fg); border-radius: 6px;
                          padding: 4px 10px; cursor: pointer; font-size: .9rem; }
  .anim-controls input[type=range] { flex: 1; min-width: 120px; }
  .g-turn { color: var(--muted); font-size: .85rem; font-variant-numeric: tabular-nums; min-width: 6em; }
  .key { display: inline-block; width: .9em; height: .9em; border-radius: 2px; vertical-align: -.1em; margin-right: 4px; }
</style>"""


def page(title, meta, body):
    """A whole report page: the shared style, the body, and the player script."""
    return (f'<!doctype html><html lang="pt"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title>{STYLE}</head>'
            f'<body><main><h1>{html.escape(title)}</h1><div class="meta">{meta}</div>{body}</main>{PLAYER_JS}</body></html>')


def key(name, label):
    """A colour swatch for the text: name is "us", "them", "ally", "k1".."k5", "trail" or "wall"."""
    return f'<span class="key" style="background: var(--{name})"></span>{label}'


def budgets_of(d):
    """Each rider's search budget in a stored training game: the file's `budgets`; in older files, the largest
    budget among the rider's own samples (`iterations`), or before that field, its largest root visit total (equal
    to the search's iterations)."""
    if "budgets" in d.files:
        return [int(b) for b in d["budgets"]]
    per = d["iterations"] if "iterations" in d.files else d["visits"].sum(axis=1)
    out = np.zeros(d["moves"].shape[1], np.int64)
    np.maximum.at(out, d["rider"].astype(np.int64), np.asarray(per, np.int64))
    return [int(b) for b in out]


def rider_colours(budgets, fixed=None):
    """A colour for every rider: `fixed` {rider: name} first (e.g. {7: "us"}), then each other rider its own hue
    (oranges and golds left to the fixed ones, gold being ours; blues left to the area tint), strong riders (800+
    iterations) saturated, weak ones pale."""
    fixed = dict(fixed or {})
    rest = [i for i in range(len(budgets)) if i not in fixed]
    hues = [h for h in range(0, 360, 360 // max(1, len(rest)) or 1) if not (190 <= h <= 235 or 15 <= h <= 65)] or [0]
    out = {}
    for k, i in enumerate(rest):
        h = hues[k % len(hues)] + (k // len(hues)) * 7
        out[i] = f"hsl({h}, 60%, 50%)" if budgets[i] >= 800 else f"hsl({h}, 30%, 68%)"
    return {**out, **fixed}


def starting_regions(seed, size, obstacles):
    """The separate regions the riders start in on a pre-filled board: "1 região com os 17 riders (13 396 células)",
    or each region's riders and cells."""
    from tron.encoding import from_game
    from tron.engine import TronGame
    from tron.optimized.fill import nb_region
    board, heads, *_ = from_game(TronGame(n_riders=17, size=size, seed=seed))
    board = board | np.asarray(obstacles).astype(board.dtype)
    regions = {}
    for i in range(len(heads)):
        mask = nb_region(board, int(heads[i, 0]), int(heads[i, 1]))
        regions.setdefault(int(np.flatnonzero(mask.ravel())[0]), [int(mask.sum()), 0])[1] += 1
    parts = sorted(regions.values(), key=lambda v: -v[1])
    cells = lambda c: f"{c:,}".replace(",", " ")  # noqa: E731
    if len(parts) == 1:
        return f"1 região com os {parts[0][1]} riders ({cells(parts[0][0])} células)"
    return f"{len(parts)} regiões separadas: " + ", ".join(f"{r} riders em {cells(c)} células" for c, r in parts)


def training_clip(path, size, caption, **kw):
    """A whole stored training game (agents/mcts/train/generate.py's .npz): each strong rider (800 iterations or
    more) its own colour, the weak riders grey, the starting obstacles dark."""
    from pathlib import Path
    with np.load(path) as d:
        moves = d["moves"]
        obstacles = d["obstacles"] if "obstacles" in d.files else None
        layout = str(d["obstacle_kind"]) if "obstacle_kind" in d.files else "nenhum"
        budgets = d["budgets"]
    seed = int(Path(path).stem.split("_")[1])
    data = frames(seed, moves, size, obstacles=obstacles)
    strong = [i for i, b in enumerate(budgets) if b >= 800]
    weak = [int(b) for b in budgets if b < 800]
    colours = rider_colours(budgets)
    start = ""
    if obstacles is not None and np.asarray(obstacles).any():
        start = f" No início: {np.asarray(obstacles).mean():.0%} do tabuleiro ocupado; " + starting_regions(seed, size, obstacles) + "."
    text = (f"{caption} Semente {seed}, obstáculos: <code>{layout}</code>; a partida inteira, {len(moves)} turnos.{start} "
            f"Cada rider tem a sua cor: os {len(strong)} de 800 iterações em cores fortes, os {len(weak)} riders fracos em tons claros"
            + (f" ({min(weak)}–{max(weak)} iterações nesta partida)" if weak else "") + "; a escuro: os obstáculos.")
    return player(data, colours=colours, per_tick=max(1, len(moves) // 300), tick_ms=40, caption=text, **kw)


def archive_game(source, seed):
    """A game of the archive (tron/archive.py) by its source and seed."""
    from tron import archive
    rows = archive.query(source=source, seed=seed)
    if not rows:
        raise KeyError(f"{source} seed {seed} is not in the archive (python data/import_games.py)")
    return archive.load(rows[0]["id"])


def archive_frames(game, first=0, last=None):
    """frames() for an archived game: its own starts and obstacles."""
    starts = np.asarray(game["starts"])
    return frames(None, game["moves"], game["size"], obstacles=game["obstacles"], first=first, last=last,
                  start=(starts[:, :2], starts[:, 2]))


def archive_clip(game, caption, **kw):
    """A whole archived training game: each strong rider (800+ iterations) a strong colour, weak riders paler,
    starting obstacles dark, and the regions the riders start in."""
    data = archive_frames(game)
    budgets = game.get("budgets") or [800] * game["riders"]
    strong = [b for b in budgets if b >= 800]
    weak = [b for b in budgets if b < 800]
    start = ""
    if game["obstacles"] is not None:
        start = (f" No início: {game['obstacles'].mean():.0%} do tabuleiro ocupado; "
                 + regions_at_start(game["starts"], game["size"], game["obstacles"]) + ".")
    text = (f"{caption} Semente {game.get('seed')}, obstáculos: <code>{game.get('layout', 'nenhum')}</code>; a partida "
            f"inteira, {game['turns']} turnos.{start} Cada rider tem a sua cor: os {len(strong)} de 800 iterações em cores "
            f"fortes" + (f", os {len(weak)} riders fracos ({min(weak)}–{max(weak)} iterações) em tons claros" if weak else "")
            + "; a escuro: os obstáculos.")
    return player(data, colours=rider_colours(budgets), per_tick=max(1, game["turns"] // 300), tick_ms=40, caption=text, **kw)


def regions_at_start(starts, size, obstacles):
    """starting_regions() from explicit starts."""
    from tron.optimized.fill import nb_region
    starts = np.asarray(starts)
    board = np.zeros((size, size), np.uint8)
    board[starts[:, 0], starts[:, 1]] = 1
    board |= np.asarray(obstacles).astype(np.uint8)
    regions = {}
    for r, c, _ in starts:
        mask = nb_region(board, int(r), int(c))
        regions.setdefault(int(np.flatnonzero(mask.ravel())[0]), [int(mask.sum()), 0])[1] += 1
    parts = sorted(regions.values(), key=lambda v: -v[1])
    cells = lambda c: f"{c:,}".replace(",", " ")  # noqa: E731
    if len(parts) == 1:
        return f"1 região com os {parts[0][1]} riders ({cells(parts[0][0])} células)"
    return f"{len(parts)} regiões separadas: " + ", ".join(f"{r} riders em {cells(c)} células" for c, r in parts)
