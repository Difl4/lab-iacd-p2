"""Writes report.html: the paired games of the opponent models and of the counting sessions, as tables and as real
games animated. Prints the same tables (and the carry-over split by game index) to the terminal.

    python report.py        # writes report.html

The games come from the archive (data/games, tron/archive.py): sources opponent-model/arena800 and
opponent-model/count16, imported with data/import_games.py paired (see README.md). Move times are not in the archive:
results/*.txt hold paired_report.py's output, which reads them from the run folders.
"""

import math
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.gameview import archive_frames, page, player  # noqa: E402
from tron import archive  # noqa: E402

ARENA, COUNT = "opponent-model/arena800", "opponent-model/count16"
COUNT_FIRST, COUNT_LEN = 9990000, 16      # arena/run_sessions.sh: session k plays seeds FIRST + k LEN ...
NAME = {
    "radius7": "raio 7 (o agente de antes): a rede move os adversários a ≤ 7 células",
    "table": "tabela: todos os adversários pela tabela",
    "wallblind": "tabela cega às paredes",
    "nearest2": "a rede move os 2 mais próximos",
    "nearest1+table": "a rede move o mais próximo, a tabela os outros",
    "table+prev": "tabela + jogada anterior conhecida",
    "counting": "+ contagem por adversário",
    "counting+carry": "+ contagem levada entre partidas",
    "greedy_space": "greedy_space",
    "mm_fill": "minimax mm_fill",
    "mm_ordering": "minimax mm_ordering",
    "mm_paranoid_all": "minimax mm_paranoid_all",
    "mm_brs": "minimax mm_brs",
}
COLOUR = {
    "radius7": "k5", "table": "k1", "wallblind": "k2", "nearest2": "k3", "nearest1+table": "k4",
    "table+prev": "k2", "counting": "us", "counting+carry": "k3",
    "greedy_space": "hsl(0, 0%, 55%)", "mm_fill": "hsl(150, 55%, 38%)", "mm_ordering": "hsl(95, 50%, 42%)",
    "mm_paranoid_all": "hsl(5, 70%, 52%)", "mm_brs": "hsl(200, 20%, 45%)",
}
T975 = [(1, 12.706), (2, 4.303), (3, 3.182), (4, 2.776), (5, 2.571), (6, 2.447), (7, 2.365), (8, 2.306), (9, 2.262),
        (10, 2.228), (15, 2.131), (20, 2.086), (30, 2.042), (40, 2.021), (60, 2.000), (120, 1.980)]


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
    """Per arm: mean rank, and the difference base - arm per game (> 0 = the arm finished ahead) with its interval."""
    games = [per_arm(r) for r in rows]
    arms = sorted({k for g in games for k in g}, key=lambda a: (a != base, a not in NAME or a.startswith(("mm_", "greedy")), a))
    return [(a, st.mean(g[a] for g in games), None if a == base else interval([g[base] - g[a] for g in games]))
            for a in arms], len(games)


def game_index(row):
    return (row["seed"] - COUNT_FIRST) % COUNT_LEN


def carry_split(rows):
    """counting+carry minus counting by the game's place in its session: in a first game nothing is carried."""
    out = {}
    for r in rows:
        g = per_arm(r)
        out.setdefault("primeira partida da sessão" if game_index(r) == 0 else "partidas seguintes", []).append(
            g["counting"] - g["counting+carry"])
    return {k: (interval(v), len(v)) for k, v in out.items()}


def read(lo, hi):
    if lo != lo:
        return "poucas partidas"
    return ("<span class='do'>melhor (limite inferior &gt; 0)</span>" if lo > 0 else
            "<span class='no'>pior (limite superior &lt; 0)</span>" if hi < 0 else "dentro do ruído")


def rank_table(rows, base):
    out = ["<div class='scroll'><table><tr><th>quem</th><th>lugar médio (1 = primeiro, 17 = último)</th>"
           f"<th>diferença para «{NAME[base]}» (&gt; 0 = à frente)</th><th>leitura</th></tr>"]
    for a, mean_rank, diff in rows:
        cell, verdict = ("—", "base") if diff is None else (
            f"{num(diff[0], sign=True)} [{num(diff[1], sign=True)}; {num(diff[2], sign=True)}]", read(diff[1], diff[2]))
        out.append(f"<tr><td>{swatch(a)}{NAME.get(a, a)}</td><td>{num(mean_rank)}</td><td>{cell}</td><td>{verdict}</td></tr>")
    return "".join(out) + "</table></div>"


def swatch(arm):
    c = COLOUR.get(arm, "hsl(0, 0%, 55%)")
    css = f"var(--{c})" if not c.startswith("hsl") else c
    return f'<span class="key" style="background: {css}"></span>'


def clip(row, caption):
    data = archive_frames(archive.load(row["id"]))
    colours = {i: COLOUR.get(seat, "hsl(0, 0%, 55%)") for i, seat in enumerate(row["seats"])}
    g = per_arm(row)
    here = "; ".join(f"{swatch(a)}{NAME.get(a, a)} {num(g[a], 1)}" for a in sorted(g, key=g.get))
    return player(data, colours=colours, per_tick=max(1, row["turns"] // 300), tick_ms=40,
                  caption=f"{caption} Semente {row['seed']}, a partida inteira até todos estarem isolados "
                          f"({row['turns']} turnos). Lugar médio de cada um nesta partida: {here}.")


def picks(rows, key):
    """Three games: the median of `key` and the two ends (the arm's best and worst game against the base)."""
    s = sorted(rows, key=key)
    return [("o melhor jogo", s[-1]), ("um jogo mediano", s[len(s) // 2]), ("o pior jogo", s[0])]


MOVE = ("em frente", "esquerda", "direita")
SEARCH_CSS = """<style>
  .sgame { margin: 18px 0 30px; }
  .sgame canvas { width: 100%; max-width: 768px; height: auto; image-rendering: pixelated; display: block;
                  border-radius: 6px; margin: 8px 0; touch-action: manipulation; }
  .sgame .bar { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .sgame .bar input[type=range] { flex: 1 1 160px; }
  .sgame .who { display: flex; flex-wrap: wrap; gap: 4px 14px; margin: 6px 0; font-size: 0.9em; }
  .sgame .who label { cursor: pointer; }
  .sgame table { font-size: 0.85em; }
  .sgame td, .sgame th { padding: 2px 8px; }
  .sgame .layers { margin: 4px 0; font-size: 0.9em; display: flex; gap: 14px; flex-wrap: wrap; }
  :root { --opp: #7b3fc4; }
  @media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --opp: #c9a0ff; } }
  :root[data-theme="dark"] { --opp: #c9a0ff; }
</style>"""
SEARCH_JS = """<script>
(() => {
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const colour = c => c.startsWith("hsl") ? c : css("--" + c);
  const MOVE = ["em frente", "esquerda", "direita"];
  document.querySelectorAll("figure.sgame").forEach(async fig => {
    const d = JSON.parse(fig.querySelector("script.data").textContent);
    const info0 = fig.querySelector(".turninfo");
    if (typeof DecompressionStream === "undefined") { info0.textContent = "Este browser não descomprime gzip (DecompressionStream): as procuras não se podem mostrar."; return; }
    info0.textContent = "a descomprimir as procuras…";
    const bin = Uint8Array.from(atob(fig.querySelector("script.pack").textContent.trim()), ch => ch.charCodeAt(0));
    const stream = new Uint16Array(await new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
    // a layer = groups [level, count, first cell, gaps to the next cells...]
    function cells(off, len, f) {
      let i = off, total = 0;
      const end = off + len;
      while (i < end) {
        const lv = stream[i], k = stream[i + 1];
        let c = stream[i + 2];
        if (f) f(c, lv);
        for (let j = 1; j < k; j++) { c += stream[i + 2 + j]; if (f) f(c, lv); }
        total += k; i += 2 + k;
      }
      return total;
    }
    const L = s => ({root: s.slice(0, 3), move: s[3], own: [s[4], s[5]], opp: [s[6], s[7]]});
    const n = d.n, S = 6, T = d.turns.length;
    const cv = fig.querySelector("canvas"), g = cv.getContext("2d");
    cv.width = cv.height = n * S;
    const slider = fig.querySelector("input[type=range]"), info = fig.querySelector(".turninfo");
    const table = fig.querySelector("tbody"), playBtn = fig.querySelector(".play");
    slider.max = T - 1;
    let pick = d.default;
    const layer = {own: true, opp: true};
    fig.querySelectorAll(".who input[name]").forEach(b => b.addEventListener("change", () => { pick = b.value; draw(); }));
    fig.querySelectorAll(".layers input").forEach(b => b.addEventListener("change", () => { layer[b.value] = b.checked; draw(); }));
    // owner of every cell at turn t: the turn it was entered, so one pass draws any turn
    const entered = new Int32Array(n * n).fill(1 << 30), by = new Int16Array(n * n).fill(-1);
    d.starts.forEach((c, s) => { entered[c] = 0; by[c] = s; });
    d.turns.forEach((tt, t) => tt.enter.forEach(([c, s]) => { if (entered[c] > t + 1) { entered[c] = t + 1; by[c] = s; } }));
    const heads = [];       // per turn: [cell, seat] of each living rider at the start of that turn
    let now = d.starts.map((c, s) => [c, s]);
    for (let t = 0; t < T; t++) {
      heads.push(now);
      const moved = new Map(d.turns[t].enter.map(([c, s]) => [s, c]));
      now = now.filter(([c, s]) => !d.turns[t].died.includes(s)).map(([c, s]) => [moved.has(s) ? moved.get(s) : c, s]);
    }
    let t = 0, timer = null;
    function draw() {
      g.fillStyle = css("--free"); g.fillRect(0, 0, n * S, n * S);
      for (let c = 0; c < n * n; c++) {
        if (entered[c] > t) continue;
        const r = Math.floor(c / n), k = c % n, seat = by[c];
        g.fillStyle = css("--trail"); g.fillRect(k * S, r * S, S, S);
        g.globalAlpha = d.arm[seat] ? 0.55 : 0.35; g.fillStyle = colour(d.colour[seat]); g.fillRect(k * S, r * S, S, S);
        g.globalAlpha = 1;
      }
      const here = Object.fromEntries(Object.entries(d.turns[t].search).map(([k, v]) => [k, L(v)])), mine = here[pick];
      if (mine) for (const [name, tint] of [["opp", css("--opp")], ["own", colour(d.colour[pick])]]) {
        if (!layer[name]) continue;
        g.fillStyle = tint;
        cells(...mine[name], (c, lv) => {
          g.globalAlpha = 0.1 + 0.85 * lv / d.levels;
          g.fillRect((c % n) * S, Math.floor(c / n) * S, S, S);
        });
      }
      g.globalAlpha = 1;
      heads[t].forEach(([c, s]) => {
        const r = Math.floor(c / n), k = c % n;
        g.fillStyle = colour(d.colour[s]); g.fillRect(k * S - 2, r * S - 2, S + 4, S + 4);
        g.strokeStyle = css("--fg"); g.lineWidth = d.arm[s] ? 2 : 1; g.strokeRect(k * S - 2, r * S - 2, S + 4, S + 4);
        if (String(s) === String(pick)) { g.lineWidth = 3; g.strokeRect(k * S - 6, r * S - 6, S + 12, S + 12); }
      });
      slider.value = t;
      info.textContent = `turno ${t + 1} de ${T} · ` + (mine
        ? `${d.label[pick]}: a sua árvore em ${cells(...mine.own)} células, os adversários simulados em ${cells(...mine.opp)}`
        : `${d.label[pick]} não procura neste turno (${d.dead[pick] !== undefined && t >= d.dead[pick] ? "morreu" : "isolado ou ainda a começar"})`);
      table.innerHTML = d.order.filter(seat => here[seat]).map(seat => [seat, here[seat]]).map(([seat, s]) => {
        const tot = s.root.reduce((a, b) => a + b, 0) || 1;
        const bold = String(seat) === String(pick) ? " style='font-weight:700'" : "";
        return `<tr${bold}><td><span class="key" style="background:${colour(d.colour[seat])}"></span>${d.label[seat]}</td>` +
          `<td>${s.root.map((v, a) => `${MOVE[a]} ${Math.round(100 * v / tot)}%`).join(" · ")}</td>` +
          `<td>joga ${MOVE[s.move]}</td><td>${cells(...s.own)} / ${cells(...s.opp)}</td></tr>`;
      }).join("") || "<tr><td colspan=4>nenhum rider nosso procura neste turno (mortos ou isolados)</td></tr>";
    }
    const go = k => { t = Math.max(0, Math.min(T - 1, k)); draw(); };
    fig.querySelector(".prev").addEventListener("click", () => go(t - 1));
    fig.querySelector(".next").addEventListener("click", () => go(t + 1));
    slider.addEventListener("input", () => go(+slider.value));
    const speed = fig.querySelector("select");
    function stop() { clearInterval(timer); timer = null; playBtn.textContent = "▶ jogar a partida"; }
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
SEARCH_NAME = {"radius7": "raio 7 (o agente de antes)", "table": "tabela, jogada anterior esquecida",
               "table+prev": "tabela + jogada anterior", "counting": "+ contagem (o agente de agora)",
               "counting+carry": "+ contagem levada"}


def search_game(path):
    """One recorded game (search_record.py: SEED.json and SEED.npz) as a step-through player: the board each turn and
    every search of ours. The searches' cells go into the page as the npz stream, gzipped (the browser unpacks it)."""
    import base64
    import gzip
    import json as _json
    import numpy as np
    from tron.optimized.rules import nb_step
    rec = _json.loads(path.read_text())
    with np.load(path.with_suffix(".npz")) as z:
        stream, index, root, move = z["stream"], z["index"], z["root"], z["move"]
    per_turn = [dict() for _ in rec["moves"]]
    for (t, seat, *visits), mv in zip(root.tolist(), move.tolist()):
        per_turn[t][str(seat)] = [*visits, mv, 0, 0, 0, 0]
    for t, seat, layer, off, length in index.tolist():
        per_turn[t][str(seat)][4 + 2 * layer: 6 + 2 * layer] = [off, length]
    packed = base64.b64encode(gzip.compress(stream.astype("<u2").tobytes(), 9)).decode()
    n, seats = rec["size"], rec["seats"]
    starts = np.asarray(rec["starts"])
    heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = np.ascontiguousarray(starts[:, 2], np.int8)
    board = np.zeros((n, n), np.uint8)
    board[heads[:, 0], heads[:, 1]] = 1
    alive = np.ones(len(heads), np.bool_)
    death = np.full(len(heads), -1, np.int32)
    turns = []
    for t, row in enumerate(rec["moves"]):
        before = alive.copy()
        nb_step(board, heads, heading, alive, death, t, np.asarray(row, np.int32))
        enter = [[int(heads[i, 0]) * n + int(heads[i, 1]), int(i)] for i in np.flatnonzero(alive)]
        died = [int(i) for i in np.flatnonzero(before & ~alive)]
        turns.append(dict(enter=enter, died=died, search=per_turn[t]))
    arm = {i: s if s in SEARCH_NAME else "" for i, s in enumerate(seats)}
    colour = {i: COLOUR.get(s, "hsl(0, 0%, 55%)") for i, s in enumerate(seats)}
    ours = [i for i, s in enumerate(seats) if s in SEARCH_NAME]
    order = sorted(ours, key=lambda i: (list(SEARCH_NAME).index(seats[i]), i))
    label, seen = {}, {}
    for i in order:
        seen[seats[i]] = seen.get(seats[i], 0) + 1
        label[i] = f"{SEARCH_NAME[seats[i]]}, rider {'AB'[seen[seats[i]] - 1]} (lugar {int(rec['ranks'][i])})"
    dead = {}
    for t, tt in enumerate(turns):
        for s_ in tt["died"]:
            dead.setdefault(s_, t)
    default = next(i for i in order if seats[i] == "counting")
    data = dict(n=n, starts=[int(r) * n + int(c) for r, c, _ in rec["starts"]], turns=turns, arm=arm, colour=colour,
                name=SEARCH_NAME, levels=rec["levels"], label=label, dead=dead, default=str(default),
                order=[str(i) for i in order])
    boxes = "".join(f'<label><input type="radio" name="agent-{rec["seed"]}" value="{i}"{" checked" if i == default else ""}> '
                    f'{swatch(seats[i])}{label[i]}</label>' for i in order)
    others = sorted({s for s in seats if s not in SEARCH_NAME})
    ranks = {}
    for s, r in zip(seats, rec["ranks"]):
        ranks.setdefault(s, []).append(r)
    rank_line = "; ".join(f"{SEARCH_NAME.get(s, NAME.get(s, s))} {', '.join(str(int(x)) for x in sorted(v))}"
                          for s, v in sorted(ranks.items(), key=lambda kv: min(kv[1])))
    layers = ('<div class="layers"><label><input type="checkbox" value="own" checked> a árvore do agente (as suas jogadas '
              'simuladas, na cor dele)</label><label><input type="checkbox" value="opp" checked> '
              '<span class="key" style="background: var(--opp)"></span>os adversários que ele simula</label></div>')
    return (f'<figure class="sgame" tabindex="0"><p><b>Que agente ver:</b></p><div class="who">{boxes}</div>{layers}'
            '<div class="bar"><button type="button" class="prev">◀ jogada anterior</button>'
            '<button type="button" class="next">jogada seguinte ▶</button>'
            '<button type="button" class="play">▶ jogar a partida</button>'
            '<select aria-label="velocidade"><option value="250">lento</option><option value="90" selected>normal</option>'
            '<option value="30">rápido</option></select>'
            '<input type="range" min="0" value="0" aria-label="turno"></div>'
            '<canvas aria-label="o tabuleiro e as procuras"></canvas><p class="turninfo"></p>'
            '<div class="scroll"><table><thead><tr><th>quem</th><th>visitas na raiz</th><th>jogada</th>'
            '<th>células: árvore / adversários</th></tr></thead><tbody></tbody></table></div>'
            f"<figcaption>Semente {rec['seed']}, a partida inteira ({len(turns)} turnos, até todos estarem isolados), "
            f"o tabuleiro todo (128×128). Os outros riders: {', '.join(f'{swatch(o)}{NAME.get(o, o)}' for o in others)}. "
            f"Lugares finais: {rank_line}. Cada procura repetida escolheu a jogada que a partida registou em "
            f"{rec['agree']} de {rec['searched']} casos.</figcaption>"
            f'<script type="application/json" class="data">{_json.dumps(data, separators=(",", ":"))}</script>'
            f'<script type="application/octet-stream" class="pack">{packed}</script></figure>')


def search_section():
    files = sorted(p for p in (HERE / "results").glob("search_*.json") if p.with_suffix(".npz").exists())
    if not files:
        return ""
    body = """
<h2>3. A procura de cada agente, jogada a jogada</h2>
<p>Uma partida real das sessões de contagem, os nossos 10 riders e os 7 dos outros, com <b>a procura de um agente
nosso à escolha</b> em cada turno. Cada procura foi repetida tal como na partida (as mesmas definições, a mesma memória dos adversários, 800 iterações numa
árvore com a semente tirada da posição) e registada: cada vez que a procura põe um rider (o nosso ou um adversário
simulado) numa célula, essa célula conta. Há duas camadas: <b>a árvore do agente</b> (as células onde a
procura pôs o nosso rider, na cor do agente) e <b>os adversários que ele simula</b> (as células onde a procura pôs os
outros riders, a roxo). Cada célula é <b>mais forte quanto mais iterações passaram por ali</b> (escala logarítmica; só
células com pelo menos 1% das iterações). Os rastos já feitos têm a cor de quem os fez; as cabeças são os quadrados
com contorno, e a do agente escolhido tem um segundo contorno. «Jogada seguinte» avança um turno (também as setas do
teclado); «jogar a partida» corre-a toda. A tabela por baixo dá, para cada agente nosso nesse turno, as visitas na
raiz e a jogada.</p>
"""
    return SEARCH_CSS + body + "".join(search_game(f) for f in files) + SEARCH_JS


def text_table(title, rows, n, base):
    print(f"\n{title}: {n} games, difference vs {base} (> 0 = ahead), 95% t-interval")
    for a, mean_rank, diff in rows:
        d = "" if diff is None else f"{diff[0]:+.2f} [{diff[1]:+.2f}, {diff[2]:+.2f}]"
        print(f"  {a:16s} mean rank {mean_rank:5.2f}  {d}")


def main():
    arena = sorted(archive.query(source=ARENA), key=lambda r: r["seed"])
    count = sorted(archive.query(source=COUNT), key=lambda r: r["seed"])
    a_rows, a_n = paired(arena, "radius7")
    c_rows, c_n = paired(count, "table") if count else ([], 0)
    split = carry_split(count) if count else {}
    text_table(ARENA, a_rows, a_n, "radius7")
    if count:
        text_table(COUNT, c_rows, c_n, "table")
        print("\ncounting+carry minus counting (> 0 = carry ahead), by the game's place in its session:")
        for k, ((m, lo, hi), n) in split.items():
            print(f"  {k:28s} {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  n={n}")

    gain = lambda r: per_arm(r)["radius7"] - per_arm(r)["table"]  # noqa: E731
    body = f"""
<p class="lead">Dentro da procura, os outros riders também se mexem: em cada iteração cada adversário dá um passo
simulado. Como se escolhe esse passo é o <b>modelo dos adversários</b>. Comparam-se aqui modelos em partidas
emparelhadas (as mesmas sementes, todas as variantes na mesma partida), 17 riders, 128². O texto completo, com o
método e os limites, está no <code>README.md</code> desta pasta.</p>

<h2>1. Arena a 800 iterações: que modelo dos adversários ({a_n} partidas)</h2>
<p>Todas as variantes são o mesmo agente (<code>net1</code>, 800 iterações por jogada), 3 lugares cada, mais 2
<code>greedy_space</code>; só muda o modelo dos adversários simulados. A tabela é a das nossas partidas de treino
(<code>straight_selfplay_open.json</code>). Nesta arena a jogada anterior de cada adversário era sempre lida como
«seguiu em frente» no primeiro passo simulado (ver o README).</p>
{rank_table(a_rows, "radius7")}
"""
    for label, row in picks(arena, gain):
        body += clip(row, f"<b>Arena a 800 iterações, {label} da tabela contra o raio 7</b> (diferença "
                          f"{num(gain(row), 1, sign=True)} lugares).")
    if count:
        body += f"""
<h2>2. Sessões de contagem: 16 partidas no mesmo processo ({c_n} partidas, leitura intermédia)</h2>
<p>Cinco variantes nossas, 2 lugares cada, contra os agentes minimax da equipa (a 0,25 s por jogada) e o
<code>greedy_space</code>. Uma sessão são 16 partidas seguidas no mesmo processo, para que o que o agente guarda em
memória passe de uma partida para a seguinte. A tabela é a das partidas das outras equipas
(<code>straight_staff_open.json</code>).</p>
{rank_table(c_rows, "table")}
<p>A contagem levada entre partidas só pode ajudar a partir da segunda partida de uma sessão (na primeira não há nada
para levar). «+ contagem levada» menos «+ contagem por adversário», por lugar da partida na sessão:</p>
<div class='scroll'><table><tr><th>partidas</th><th>n</th><th>diferença (&gt; 0 = levar ajudou)</th></tr>
""" + "".join(f"<tr><td>{k}</td><td>{n}</td><td>{num(m, sign=True)} [{num(lo, sign=True)}; {num(hi, sign=True)}]</td></tr>"
              for k, ((m, lo, hi), n) in split.items()) + "</table></div>"
        cgain = lambda r: per_arm(r)["table"] - per_arm(r)["counting"]  # noqa: E731
        for label, row in picks(count, cgain):
            body += clip(row, f"<b>Sessões de 16, {label} da contagem contra a tabela</b> (diferença "
                              f"{num(cgain(row), 1, sign=True)} lugares; partida {game_index(row) + 1} de 16 da sessão).")
    body += search_section()
    (HERE / "report.html").write_text(page("Modelo dos adversários na procura",
                                           "Partidas emparelhadas, 17 riders, 128², 800 iterações por jogada", body))
    print(f"\nwrote {HERE / 'report.html'}")


if __name__ == "__main__":
    main()
