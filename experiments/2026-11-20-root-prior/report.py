"""Writes report.html: what the foveated MLP sees and how its root prior moves the search (results/mlp_SEED.*, from
mlp_record.py), then the paired games that took it from an idea to the submitted agent (the archive's root-prior/*
sources, data/import_games.py paired), as tables and real games animated. Prints the tables to the terminal too.

    python report.py        # writes report.html
"""
import base64
import gzip
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.gameview import archive_frames, page, player  # noqa: E402
from tron import archive  # noqa: E402

NAME = {
    "play": "main (net1, sem a MLP)",
    "agent:play": "MLP na raiz, k = 1",
    "agent:play_k05": "MLP na raiz, k = 0,5",
    "agent:play_k2": "MLP na raiz, k = 2",
    "agent:play_s15_05": "abertura afiada: k 1,5 → 0,5",
    "agent:play_s1_025": "k 1 → 0,25",
    "agent:play_s025_1": "k 0,25 → 1",
    "agent:play_node": "MLP em todos os nós",
    "agent:play_learned": "k aprendido por jogada",
    "agent:play_s15_05_shared": "abertura afiada + uma árvore partilhada (o submetido)",
}
COLOUR = {"play": "k5", "agent:play": "k1", "agent:play_k05": "k2", "agent:play_k2": "k4", "agent:play_s15_05": "us",
          "agent:play_s1_025": "k3", "agent:play_s025_1": "k4", "agent:play_node": "k1", "agent:play_learned": "k3",
          "agent:play_s15_05_shared": "ally"}
T975 = [(1, 12.706), (2, 4.303), (3, 3.182), (4, 2.776), (5, 2.571), (6, 2.447), (7, 2.365), (8, 2.306), (9, 2.262),
        (10, 2.228), (15, 2.131), (20, 2.086), (30, 2.042), (40, 2.021), (60, 2.000), (120, 1.980)]
MOVE = ("em frente", "esquerda", "direita")


def tcrit(df):
    return next((t for n, t in T975 if df <= n), 1.96)


def num(x, d=2, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace(".", ",").replace("-", "−")


def interval(diffs):
    m = st.mean(diffs)
    if len(diffs) < 2:
        return m, float("nan"), float("nan")
    h = tcrit(len(diffs) - 1) * st.stdev(diffs) / math.sqrt(len(diffs))
    return m, m - h, m + h


def per_arm(row):
    ranks = {}
    for seat, rank in zip(row["seats"], row["ranks"]):
        ranks.setdefault(seat, []).append(rank)
    return {k: st.mean(v) for k, v in ranks.items()}


def paired(rows, base):
    """Per arm: mean rank, and base - arm per game (> 0 = the arm finished ahead of the base) with its interval."""
    games = [per_arm(r) for r in rows]
    arms = sorted({k for g in games for k in g}, key=lambda a: (a != base, list(NAME).index(a) if a in NAME else 99))
    return [(a, st.mean(g[a] for g in games), None if a == base else interval([g[base] - g[a] for g in games]))
            for a in arms], len(games)


def read(lo, hi):
    if lo != lo:
        return "poucas partidas"
    return ("<span class='do'>à frente (limite inferior &gt; 0)</span>" if lo > 0 else
            "<span class='no'>atrás (limite superior &lt; 0)</span>" if hi < 0 else "dentro do ruído")


def swatch(arm):
    c = COLOUR.get(arm, "hsl(0, 0%, 55%)")
    return f'<span class="key" style="background: {c if c.startswith("hsl") else f"var(--{c})"}"></span>'


def rank_table(rows, base):
    out = ["<div class='scroll'><table><tr><th>quem</th><th>lugar médio (1 = primeiro, 16 = último)</th>"
           f"<th>lugares ganhos a «{NAME[base]}» por partida, 95%</th><th>leitura</th></tr>"]
    for a, mean_rank, diff in rows:
        cell, verdict = ("—", "base") if diff is None else (
            f"{num(diff[0], sign=True)} [{num(diff[1], sign=True)}; {num(diff[2], sign=True)}]", read(diff[1], diff[2]))
        out.append(f"<tr><td>{swatch(a)}{NAME.get(a, a)}</td><td>{num(mean_rank)}</td><td>{cell}</td><td>{verdict}</td></tr>")
    return "".join(out) + "</table></div>"


def text_table(title, rows, n, base):
    print(f"\n{title}: {n} games, base {base}")
    for a, mean_rank, diff in rows:
        d = "" if diff is None else f"  {diff[0]:+.2f} [{diff[1]:+.2f}, {diff[2]:+.2f}]"
        print(f"  {a:28s} mean rank {mean_rank:5.2f}{d}")


def clip(row, caption):
    data = archive_frames(archive.load(row["id"]))
    colours = {i: COLOUR.get(seat, "hsl(0, 0%, 55%)") for i, seat in enumerate(row["seats"])}
    g = per_arm(row)
    here = "; ".join(f"{swatch(a)}{NAME.get(a, a)} {num(g[a], 1)}" for a in sorted(g, key=g.get))
    return player(data, colours=colours, per_tick=max(1, row["turns"] // 300), tick_ms=40,
                  caption=f"{caption} Semente {row['seed']}, a partida inteira até todos estarem isolados "
                          f"({row['turns']} turnos). Lugar médio de cada um nesta partida: {here}.")


def rows_of(*sources):
    return sorted((r for s in sources for r in archive.query(source=s)), key=lambda r: r["seed"])


# ---------------------------------------------------------------------------------------------------------- the MLP
MLP_CSS = """<style>
  .mlp { margin: 18px 0 30px; }
  .mlp canvas { width: 100%; max-width: 768px; height: auto; image-rendering: pixelated; display: block;
                border-radius: 6px; margin: 8px 0; touch-action: manipulation; }
  .mlp .bar { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .mlp .bar input[type=range] { flex: 1 1 160px; }
  .mlp .layers { margin: 6px 0; font-size: 0.9em; display: flex; gap: 6px 16px; flex-wrap: wrap; }
  .mlp .layers label { cursor: pointer; }
  .mlp table { font-size: 0.85em; }
  .mlp td, .mlp th { padding: 2px 8px; }
  .mlp .pbar { display: inline-block; height: 0.8em; vertical-align: middle; background: var(--accent);
               border-radius: 2px; margin-right: 4px; }
  .mlp .pick { font-weight: 700; }
  .mlp .strip { display: block; width: 100%; max-width: 768px; height: 22px; cursor: pointer; margin: 4px 0; }
  :root { --opp: #7b3fc4; --ext: #2f6fd6; --win: #c43f8e; }
  @media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --opp: #c9a0ff; --ext: #7aa7f0; --win: #f08cc0; } }
  :root[data-theme="dark"] { --opp: #c9a0ff; --ext: #7aa7f0; --win: #f08cc0; }
</style>"""
MLP_JS = """<script>
(() => {
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const colour = c => c.startsWith("hsl") ? c : css("--" + c);
  const MOVE = ["em frente", "esquerda", "direita"];
  const DR = [-1, 0, 1, 0], DC = [0, 1, 0, -1];
  const unpack = async (txt, Kind) => new Kind(await new Response(new Blob([Uint8Array.from(atob(txt.trim()),
      ch => ch.charCodeAt(0))]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
  document.querySelectorAll("figure.mlp").forEach(async fig => {
    const d = JSON.parse(fig.querySelector("script.data").textContent);
    const info = fig.querySelector(".turninfo");
    if (typeof DecompressionStream === "undefined") { info.textContent = "Este browser não descomprime gzip (DecompressionStream): a vista não se pode mostrar."; return; }
    info.textContent = "a descomprimir…";
    const stream = await unpack(fig.querySelector("script.pack").textContent, Uint16Array);
    const coarse = await unpack(fig.querySelector("script.coarse").textContent, Uint8Array);
    const nb = d.band_keys.length, band = new Map(d.band_keys.map((k, i) => [k, i]));
    function cells(off, len, f) {
      let i = off; const end = off + len;
      while (i < end) {
        const lv = stream[i], k = stream[i + 1]; let c = stream[i + 2];
        f(c, lv);
        for (let j = 1; j < k; j++) { c += stream[i + 2 + j]; f(c, lv); }
        i += 2 + k;
      }
    }
    const n = d.n, S = 6, T = d.turns.length, H = n / 2;
    const cv = fig.querySelector("canvas.board"), g = cv.getContext("2d");
    cv.width = cv.height = n * S;
    const slider = fig.querySelector("input[type=range]"), tbody = fig.querySelector("tbody"), playBtn = fig.querySelector(".play");
    slider.max = T - 1;
    const on = {win: true, ext: true, heads: true, own: true, opp: true};
    let which = "mlp";
    fig.querySelectorAll(".layers input[type=checkbox]").forEach(b => b.addEventListener("change", () => { on[b.value] = b.checked; draw(); }));
    fig.querySelectorAll(".layers input[type=radio]").forEach(b => b.addEventListener("change", () => { which = b.value; draw(); }));
    const entered = new Int32Array(n * n).fill(1 << 30), by = new Int16Array(n * n).fill(-1);
    d.starts.forEach((c, s) => { entered[c] = 0; by[c] = s; });
    d.enter.forEach((row, t) => row.forEach(([c, s]) => { if (entered[c] > t + 1) { entered[c] = t + 1; by[c] = s; } }));
    const pos = [];                       // per game turn: seat -> [cell, heading]
    let now = new Map(d.starts.map((c, s) => [s, [c, d.headings[s]]]));
    for (let t = 0; t <= d.enter.length; t++) {
      pos.push(now);
      if (t === d.enter.length) break;
      const nx = new Map();
      d.enter[t].forEach(([c, s]) => {
        const [c0] = now.get(s); const r0 = Math.floor(c0 / n), k0 = c0 % n, r1 = Math.floor(c / n), k1 = c % n;
        const dr = ((r1 - r0 + n + 1) % n) - 1, dc = ((k1 - k0 + n + 1) % n) - 1;
        nx.set(s, [c, dr === -1 ? 0 : dc === 1 ? 1 : dr === 1 ? 2 : 3]);
      });
      now = nx;
    }
    // the strip: the turns where the two searches choose different moves
    const strip = fig.querySelector("canvas.strip"), sg = strip.getContext("2d");
    strip.width = 768; strip.height = 22;
    function drawStrip() {
      sg.fillStyle = css("--line"); sg.fillRect(0, 0, 768, 22);
      d.turns.forEach((u, i) => {
        const x = Math.floor(i / T * 768), w = Math.max(1, Math.ceil(768 / T));
        if (u.mlp.move !== u.net1.move) { sg.fillStyle = css("--accent"); sg.fillRect(x, 2, w, 18); }
      });
      sg.fillStyle = css("--fg"); sg.fillRect(Math.floor(t / T * 768), 0, 2, 22);
    }
    strip.addEventListener("click", e => { const r = strip.getBoundingClientRect(); go(Math.floor((e.clientX - r.left) / r.width * T)); });
    let t = 0, timer = null;
    const wrap = x => ((x % n) + n) % n;
    function draw() {
      const u = d.turns[t], gt = u.turn, here = pos[gt], [me, h0] = here.get(d.seat);
      const r0 = Math.floor(me / n), c0 = me % n, right = (h0 + 1) % 4;
      g.fillStyle = css("--free"); g.fillRect(0, 0, n * S, n * S);
      for (let c = 0; c < n * n; c++) {
        if (entered[c] > gt) continue;
        g.fillStyle = css("--trail"); g.fillRect((c % n) * S, Math.floor(c / n) * S, S, S);
        if (by[c] === d.seat) { g.globalAlpha = 0.6; g.fillStyle = css("--us"); g.fillRect((c % n) * S, Math.floor(c / n) * S, S, S); g.globalAlpha = 1; }
      }
      if (on.ext) {                      // the MLP's distant board: each cell tinted by its 4x4 block's fullness
        const row = coarse.subarray(t * nb, (t + 1) * nb);
        g.fillStyle = css("--ext");
        for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
          const dr = wrap(r - r0 + H) - H, dc = wrap(c - c0 + H) - H;
          const f = dr * DR[h0] + dc * DC[h0], s = dr * DR[right] + dc * DC[right];
          const pr = wrap(H - f) - H, pc = wrap(H + s) - H, dd = Math.max(Math.abs(pr), Math.abs(pc));
          if (dd < d.lo || dd > d.hi) continue;
          const b = band.get(Math.floor(pr / d.block) * 1000 + Math.floor(pc / d.block));
          if (b === undefined) continue;
          g.globalAlpha = 0.08 + 0.55 * row[b] / 255; g.fillRect(c * S, r * S, S, S);
        }
        g.globalAlpha = 1;
      }
      const layers = which === "none" ? [] : [["opp", css("--opp"), which === "mlp" ? 1 : 3], ["own", css("--us"), which === "mlp" ? 0 : 2]];
      for (const [name, tint, li] of layers) {
        if (!on[name]) continue;
        const [off, len] = d.index[t][li];
        g.fillStyle = tint;
        cells(off, len, (c, lv) => { g.globalAlpha = 0.12 + 0.85 * lv / d.levels; g.fillRect((c % n) * S, Math.floor(c / n) * S, S, S); });
      }
      g.globalAlpha = 1;
      if (on.win) {                      // the 15x15 window, exactly what net1 sees too
        const w = (d.window - 1) / 2;
        g.strokeStyle = css("--win"); g.lineWidth = 2;
        for (const oy of [-n, 0, n]) for (const ox of [-n, 0, n])
          g.strokeRect((c0 - w + ox) * S, (r0 - w + oy) * S, d.window * S, d.window * S);
      }
      here.forEach(([c], s) => {
        const r = Math.floor(c / n), k = c % n;
        g.fillStyle = s === d.seat ? css("--us") : colour(d.colour[s]);
        g.fillRect(k * S - 2, r * S - 2, S + 4, S + 4);
        g.strokeStyle = css("--fg"); g.lineWidth = s === d.seat ? 3 : 1; g.strokeRect(k * S - 2, r * S - 2, S + 4, S + 4);
      });
      if (on.heads) {                    // the 8 nearest heads the MLP is told about, numbered nearest first
        g.font = "bold 13px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
        u.heads.forEach((s, slot) => {
          if (!here.has(s)) return;
          const [c] = here.get(s), r = Math.floor(c / n), k = c % n;
          const dr = wrap(r - r0 + H) - H, dc = wrap(k - c0 + H) - H;
          g.strokeStyle = css("--fg"); g.globalAlpha = 0.5; g.lineWidth = 1.5; g.setLineDash([4, 3]);
          g.beginPath(); g.moveTo((c0 + 0.5) * S, (r0 + 0.5) * S); g.lineTo((c0 + dc + 0.5) * S, (r0 + dr + 0.5) * S); g.stroke();
          g.setLineDash([]); g.globalAlpha = 1;
          const x = (k + 0.5) * S, y = (r + 0.5) * S - 12;
          g.fillStyle = css("--card"); g.beginPath(); g.arc(x, y, 8, 0, 7); g.fill();
          g.strokeStyle = css("--fg"); g.lineWidth = 1; g.stroke();
          g.fillStyle = css("--fg"); g.fillText(String(slot + 1), x, y + 0.5);
        });
      }
      slider.value = t;
      const bar = p => `<span class="pbar" style="width:${Math.round(60 * p)}px"></span>${Math.round(100 * p)}%`;
      const share = v => { const s = v.reduce((a, b) => a + b, 0) || 1; return v.map(x => x / s); };
      const line = (label, p, pick, note) => `<tr><td>${label}</td>` + p.map((x, a) =>
        `<td class="${a === pick ? "pick" : ""}">${bar(x)}</td>`).join("") + `<td>${note || ""}</td></tr>`;
      const amax = p => p.indexOf(Math.max(...p));
      tbody.innerHTML =
        line("net1 (a rede de sempre, só a janela)", u.p_net, amax(u.p_net)) +
        line("a MLP (janela + tabuleiro distante + cabeças)", u.p_mlp, amax(u.p_mlp)) +
        line(`prior na raiz, k = ${String(u.k).replace(".", ",")}`, u.prior, amax(u.prior), "o que a procura recebe") +
        line("visitas na raiz: com a MLP", share(u.mlp.root), u.mlp.move, `escolhe ${MOVE[u.mlp.move]}`) +
        line("visitas na raiz: só net1", share(u.net1.root), u.net1.move, `escolhe ${MOVE[u.net1.move]}`);
      info.textContent = `turno ${gt + 1} da partida (${t + 1} de ${T} procurados) · na partida jogou ${MOVE[u.played]}` +
        (u.mlp.move !== u.net1.move ? " · aqui as duas procuras escolhem jogadas diferentes" : "");
      drawStrip();
    }
    const go = k => { t = Math.max(0, Math.min(T - 1, k)); draw(); };
    fig.querySelector(".prev").addEventListener("click", () => go(t - 1));
    fig.querySelector(".next").addEventListener("click", () => go(t + 1));
    fig.querySelector(".diff").addEventListener("click", () => {
      for (let k = t + 1; k < T; k++) if (d.turns[k].mlp.move !== d.turns[k].net1.move) return go(k);
    });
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
    draw();
  });
})();
</script>"""


def mlp_game(path):
    """One mlp_record.py record as the step-through view."""
    from tron.optimized.rules import nb_step
    rec = json.loads(path.read_text())
    with np.load(path.with_suffix(".npz")) as z:
        stream, index, coarse = z["stream"], z["index"], z["coarse"]
    n, seat = rec["size"], rec["seat"]
    starts = np.asarray(rec["starts"])
    heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = np.ascontiguousarray(starts[:, 2], np.int8)
    board = np.zeros((n, n), np.uint8)
    board[heads[:, 0], heads[:, 1]] = 1
    alive = np.ones(len(heads), np.bool_)
    death = np.full(len(heads), -1, np.int32)
    last = rec["turns"][-1]["turn"] + 1
    enter = []
    for t, row in enumerate(rec["moves"][:last]):
        nb_step(board, heads, heading, alive, death, t, np.asarray(row, np.int32))
        enter.append([[int(heads[i, 0]) * n + int(heads[i, 1]), int(i)] for i in np.flatnonzero(alive)])
    idx = [[[0, 0]] * 4 for _ in rec["turns"]]
    for t, layer, off, length in index.tolist():
        idx[t][layer] = [off, length]
    colour = {i: COLOUR.get(s, "hsl(0, 0%, 55%)") for i, s in enumerate(rec["seats"])}
    turns = [{k: v for k, v in u.items()} for u in rec["turns"]]
    data = dict(n=n, seat=seat, starts=[int(r) * n + int(c) for r, c, _ in rec["starts"]],
                headings=[int(h) for _, _, h in rec["starts"]], enter=enter, turns=turns, index=idx, colour=colour,
                levels=rec["levels"], band_keys=rec["band_keys"], window=rec["window"], lo=rec["lo"], hi=rec["hi"],
                block=rec["block"])
    pack = base64.b64encode(gzip.compress(stream.astype("<u2").tobytes(), 9)).decode()
    pcoarse = base64.b64encode(gzip.compress(coarse.astype(np.uint8).tobytes(), 9)).decode()
    differ = sum(u["mlp"]["move"] != u["net1"]["move"] for u in rec["turns"])
    agree = sum(u["mlp"]["move"] == u["played"] for u in rec["turns"])
    g = per_arm(dict(seats=rec["seats"], ranks=rec["ranks"]))
    ranks = "; ".join(f"{swatch(a)}{NAME.get(a, a)} {num(v, 1)}" for a, v in sorted(g.items(), key=lambda kv: kv[1]))
    return (f'<figure class="mlp" tabindex="0">'
            '<div class="layers"><b>O que a MLP vê:</b>'
            '<label><input type="checkbox" value="win" checked> <span class="key" style="background: var(--win)"></span>a janela 15×15 (a mesma da net1)</label>'
            '<label><input type="checkbox" value="ext" checked> <span class="key" style="background: var(--ext)"></span>o tabuleiro distante, em blocos 4×4 (mais escuro = mais cheio)</label>'
            '<label><input type="checkbox" value="heads" checked> as 8 cabeças mais próximas (numeradas)</label></div>'
            '<div class="layers"><b>A procura:</b>'
            f'<label><input type="radio" name="which-{rec["seed"]}" value="mlp" checked> com a MLP na raiz (o agente submetido)</label>'
            f'<label><input type="radio" name="which-{rec["seed"]}" value="net1"> só net1 (main de antes)</label>'
            f'<label><input type="radio" name="which-{rec["seed"]}" value="none"> nenhuma</label>'
            '<label><input type="checkbox" value="own" checked> <span class="key" style="background: var(--us)"></span>a nossa árvore</label>'
            '<label><input type="checkbox" value="opp" checked> <span class="key" style="background: var(--opp)"></span>os adversários simulados</label></div>'
            '<div class="bar"><button type="button" class="prev">◀ turno anterior</button>'
            '<button type="button" class="next">turno seguinte ▶</button>'
            '<button type="button" class="diff">próxima divergência ▶▶</button>'
            '<button type="button" class="play">▶ jogar</button>'
            '<select aria-label="velocidade"><option value="300">lento</option><option value="120" selected>normal</option>'
            '<option value="40">rápido</option></select>'
            '<input type="range" min="0" value="0" aria-label="turno"></div>'
            '<canvas class="strip" aria-label="turnos em que as procuras divergem"></canvas>'
            '<canvas class="board" aria-label="o tabuleiro, o que a MLP vê e a procura"></canvas><p class="turninfo"></p>'
            '<div class="scroll"><table><thead><tr><th></th><th>em frente</th><th>esquerda</th><th>direita</th><th></th>'
            '</tr></thead><tbody></tbody></table></div>'
            f"<figcaption>Semente {rec['seed']} ({rec['source']}), o rider {seat} (a dourado), cada turno em que procurou "
            f"(vivo e ainda não isolado: {len(rec['turns'])} turnos). Cada procura repetida: {rec['iterations']} "
            f"iterações numa árvore, a mesma semente para as duas; células com pelo menos "
            f"{num(100 * rec['min_share'], 0)}% das iterações, mais fortes quanto mais iterações (escala logarítmica). "
            f"As duas procuras escolhem jogadas diferentes em {differ} turnos (as marcas azuis na faixa; clicar salta para "
            f"lá); a procura com a MLP escolheu a jogada da partida em {agree} (a partida foi jogada com 8 trabalhadores "
            f"numa árvore e muitas mais iterações). Lugares finais (média por variante): {ranks}.</figcaption>"
            f'<script type="application/json" class="data">{json.dumps(data, separators=(",", ":"))}</script>'
            f'<script type="application/octet-stream" class="pack">{pack}</script>'
            f'<script type="application/octet-stream" class="coarse">{pcoarse}</script></figure>')


def mlp_section():
    files = sorted(p for p in (HERE / "results").glob("mlp_*.json") if p.with_suffix(".npz").exists())
    body = """
<h2>1. O que a MLP vê, e como guia a procura</h2>
<p>A procura (MCTS) escolhe a jogada que mais visita. Em cada nó, antes de visitar, precisa de um palpite de quais
das 3 jogadas valem a pena: os <b>priors</b>. Até aqui vinham todos da <code>net1</code>, uma rede pequena que só vê
uma <b>janela de 15×15 células</b> à volta da nossa cabeça (rodada para a nossa direção). A <b>MLP foveada</b>
(<code>agents/mcts/fovea_root.py</code>) vê essa mesma janela e ainda:</p>
<ul>
<li><b>o tabuleiro distante</b>: o anel entre 8 e 64 células da cabeça, em blocos de 4×4, cada bloco a fração das
suas células ocupadas (~1000 números; a fóvea fina perto, a periferia grosseira longe, daí o nome);</li>
<li><b>as 8 cabeças mais próximas</b>: para cada uma, quanto está à frente e ao lado, a distância e para onde
aponta em relação a nós;</li>
<li>quantos riders ainda estão vivos.</li>
</ul>
<p>Duas camadas escondidas (256 e 128) dão as probabilidades das 3 jogadas. Só é usada <b>na raiz</b> (uma vez
por jogada, ~1 ms): a raiz recebe a mistura <code>blend(net1, MLP, k)</code>; os nós abaixo continuam com a net1
(mais rápida; a MLP em todos os nós ficou à frente numa série e no ruído na outra, secções 3 e 4). Com k ≤ 1 é a média geométrica (k = 0 só a
net1, k = 1 só a MLP); acima de 1, a MLP afiada (p<sup>k</sup>), a procura precisa de mais evidência para a
contrariar. O agente submetido usa <b>k = 1,5 até ao turno 100, a descer até 0,5 no turno 400</b>, e 0,5 daí em
diante: confiar mais na MLP na abertura, quando a janela de 15 células não chega para ver para onde ir.</p>
<p>Na vista abaixo, uma partida real do agente submetido. Em cada turno está o que a MLP vê <b>exatamente</b>: a
janela (o quadrado rosa), o tabuleiro distante tal como entra na rede (cada célula pintada com a ocupação do seu
bloco: é isto, e não as células, que a MLP recebe) e as 8 cabeças, numeradas da mais próxima. Por baixo, o mapa de
calor da <b>procura</b> repetida dessa posição duas vezes, com a mesma semente: <b>com a MLP na raiz</b> e <b>só com a
net1</b>; a dourado onde a procura levou o nosso rider, a roxo os adversários que simulou. A tabela dá as
probabilidades de cada um e as visitas na raiz de cada procura. «Próxima divergência» salta para o próximo turno
em que as duas procuras escolhem jogadas diferentes.</p>
"""
    if not files:
        return body + "<p><i>(sem gravações: python mlp_record.py)</i></p>"
    return MLP_CSS + body + "".join(mlp_game(f) for f in files) + MLP_JS


def main():
    studies = [
        ("ksweep", ["root-prior/ksweep"], "play",
         "2. Que força dar à MLP: k fixo, 72 partidas",
         "16 lugares (4 por variante, sem enchimento), 1 s por jogada, <b>uma árvore num núcleo por lugar</b> (o "
         "que corríamos antes de saber dos 8 núcleos). Contra main (net1 sem a MLP). k = 0,5 e k = 1 ficam à frente; "
         "k = 2 (a MLP afiada o jogo todo) não."),
        ("schedule", ["root-prior/schedule"], "agent:play_k05",
         "3. k ao longo da partida, e a MLP em todos os nós: 130 partidas",
         "As mesmas condições, contra o melhor k fixo (0,5). A abertura afiada (k 1,5 até ao turno 100, a descer até "
         "0,5 no turno 400) é a única com o intervalo acima de zero. «MLP em todos os nós» usa-a em vez da net1 em "
         "toda a árvore (0,83× as iterações, por ser mais lenta)."),
        ("learned", ["root-prior/learned-k"], "agent:play_k05",
         "4. Um k aprendido por jogada: 58 partidas",
         "k = 2·sigmoide(w·características) em cada raiz, ajustado em posições de referência (procuras de 51 200 "
         "iterações). O ajuste levou k para ~0 em todo o lado: jogada a jogada, a referência não vê o ganho da MLP. "
         "Em partidas o k aprendido ficou atrás do k fixo 0,5 (no ruído); os jogos, não as posições, são o juiz. Nesta "
         "série a MLP em todos os nós ficou à frente, na anterior não: não foi levada às partidas a 8 árvores, onde "
         "seguiu a abertura afiada, a única acima de zero nas 130 partidas."),
        ("eight", ["root-prior/eight-trees-laptop", "root-prior/eight-trees-desktop"], "play",
         "5. Como no torneio: 8 árvores por jogador, 3 partidas",
         "O torneio dá 8 núcleos a cada jogador, um de cada vez. Aqui cada lugar procura com 8 árvores e as iterações "
         "de cada jogada fixas ao orçamento medido de 8 núcleos (<code>budget_laptop.json</code>, "
         "<code>budget_desktop.json</code>: ~4 600 a 17 000 iterações por árvore, a subir com o tabuleiro cheio), 8 "
         "contra 8. A abertura afiada ganhou as 3, com todos os vencedores do seu lado; poucas partidas, por isso o "
         "intervalo é largo."),
        ("shared", ["root-prior/shared-tree-laptop", "root-prior/shared-tree-desktop"], "agent:play_s15_05",
         "6. Uma árvore partilhada pelos 8 núcleos: 9 partidas",
         "Em vez de 8 árvores separadas (cada uma vê 1/8 das iterações), uma árvore que os 8 núcleos procuram ao mesmo "
         "tempo (atómicos em Numba). Fica tão funda como uma árvore com 8× as iterações (profundidade média 12,2 contra "
         "8,1) por ~7% de rapidez. Em 9 partidas: empate (8,45 contra 8,55). Fica no agente por ser no mínimo igual e "
         "mais fundo; provar a diferença custaria dezenas de partidas."),
    ]
    body = """
<p class="lead">O agente submetido é o MCTS de sempre (net1, o modelo dos adversários pela tabela) com duas mudanças:
<b>a raiz de cada procura começa com os palpites de uma rede que vê mais longe</b> (a MLP foveada), mais confiada na
abertura, e <b>os 8 núcleos trabalham numa só árvore</b>. A secção 1 mostra o que essa rede vê e o que muda na
procura; as seguintes, as partidas emparelhadas que levaram até aqui (as mesmas sementes, as variantes na mesma
partida, 16 riders, 128², até todos estarem isolados).</p>
""" + mlp_section()
    for key, sources, base, title, text in studies:
        rows = rows_of(*sources)
        if not rows:
            continue
        table, n = paired(rows, base)
        text_table(title, table, n, base)
        body += f"<h2>{title}</h2><p>{text}</p>{rank_table(table, base)}"
        if key in ("eight", "shared"):
            arm = "agent:play_s15_05" if key == "eight" else "agent:play_s15_05_shared"
            gain = lambda r, a=arm, b=base: per_arm(r)[b] - per_arm(r)[a]  # noqa: E731
            s = sorted(rows, key=gain)
            for label, row in (("o melhor jogo", s[-1]), ("o pior jogo", s[0])):
                body += clip(row, f"<b>{label} de «{NAME[arm]}» contra «{NAME[base]}»</b> (diferença "
                                  f"{num(gain(row), 1, sign=True)} lugares).")
    body += """
<h2>7. Medições fora das partidas</h2>
<div class='scroll'><table><tr><th>pergunta</th><th>medido</th><th>leitura</th></tr>
<tr><td>Mais árvores em paralelo, ou uma mais funda? (9 Nov, 300 posições de abertura, 4 sementes; concordância
com uma árvore de 50 000 iterações guiada pela rede, nas 265 posições em que as suas 2 corridas concordam)</td>
<td>1×1600 0,939; 2×800 0,905; 4×400 0,890; 8×200 0,858; 1×3200 0,955; 8×1600 0,936</td>
<td>Com as mesmas iterações, uma árvore funda escolhe melhor que muitas rasas (1×1600 − 8×200 = +0,081
[+0,050; +0,115]). Daí a árvore partilhada.</td></tr>
<tr><td>Árvore partilhada contra 8 árvores, jogada a jogada (600 posições de referência, 2 sementes)</td>
<td>passa 0,911 contra 0,897: +0,014 [−0,002; +0,031]; arrependimento −0,0019 [−0,0044; +0,0007]</td>
<td>Melhor em todas as fases, dentro do ruído; 15% das jogadas diferentes.</td></tr>
<tr><td>Profundidade (148 posições, orçamento do desktop, 8 trabalhadores)</td>
<td>profundidade média: uma árvore ×8 12,24; partilhada 12,15; 8 árvores 8,07</td>
<td>A partilhada chega à profundidade de uma árvore com todas as iterações; tempo 1,066× o das 8 árvores.</td></tr>
<tr><td>Orçamento do torneio (1 114 posições, 8 árvores em 8 núcleos, 0,95 s)</td>
<td>por árvore: turnos 0–200 ~7 100 (portátil) / 4 600 (desktop); 600–800 ~17 400 / 9 400</td>
<td>As partidas das secções 5 e 6 fixam as iterações a este modelo, para que um PC carregado não mude o
resultado.</td></tr>
</table></div>
<p>As posições de referência são procuras de 51 200 iterações com a net1: medem se uma jogada concorda com a net1
mais funda, por isso servem para comparar procuras, não para julgar uma rede nova contra a net1. Nas partidas,
a abertura afiada ganhou o que a referência dizia não existir (secção 4).</p>
"""
    (HERE / "report.html").write_text(page("A MLP na raiz e a árvore partilhada",
                                           "Partidas emparelhadas, 16 riders, 128², até todos estarem isolados",
                                           body))
    print(f"\nwrote {HERE / 'report.html'}")


if __name__ == "__main__":
    main()
