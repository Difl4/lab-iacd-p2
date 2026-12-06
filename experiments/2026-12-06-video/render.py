"""The presentation video's clips: one real official game (experiments/2026-12-03-root-seeds/agent_view.py's recording,
results/view_<game> + _numbers.npz), each clip a step of the agent with the layer that step added drawn over the board
and, where the step has one, its move probabilities beside it. 1920x1080, 30 fps, H.264, plus a still of each clip.

    python experiments/2026-12-06-video/render.py VIEW_BASE OUT_DIR [--only NAME]
      # VIEW_BASE: experiments/2026-12-03-root-seeds/results/view_2026-12-05_03 ; needs Pillow, NumPy, Numba, ffmpeg
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent)]
from mapview import load  # noqa: E402

W, H, FPS = 1920, 1080, 30
CELL, BX, BY = 8, 28, 28                      # the 128x128 board at 8 px a cell: 1024 px
PX = BX + 128 * CELL + 56                     # the panel's left edge
FONT = "/usr/share/fonts/truetype/noto/NotoSans-{}.ttf"
MOVES = ("em frente", "esquerda", "direita")

hexrgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
BG, FG, MUTED, LINE = hexrgb("#fbfaf8"), hexrgb("#1d1d1b"), hexrgb("#5f5e5a"), hexrgb("#e3e1dc")
FREE, US, ACCENT = hexrgb("#f1efea"), hexrgb("#c99a06"), hexrgb("#2f6fd6")
PALETTE = [hexrgb(c) for c in ("#2f6fd6", "#138d90", "#c43f8e", "#8a4fc4", "#7a4a2a", "#4d8c2f", "#b35c00", "#5a6acf",
                               "#9c3d54", "#2b8a6e", "#a07a00", "#6b4fa0", "#3f7fbf", "#bf5f3f", "#5f9f3f", "#8f6f4f")]
# a layer: colour, the most opacity (at level 8), and the legend's words
LAYER = {"terr": (hexrgb("#1f7a3d"), 0.40, "território que a folha conta (chegamos lá primeiro)"),
         "room": (hexrgb("#138d90"), 0.55, "isolado: a região que o solver enche"),
         "win": (hexrgb("#2f6fd6"), 0.22, "janela 15×15 à volta da cabeça"),
         "ext": (hexrgb("#8a4fc4"), 0.60, "o resto do tabuleiro em blocos 4×4 (mais escuro = mais cheio)"),
         "heads": (hexrgb("#e2543f"), 1.0, "as 8 cabeças mais próximas"),
         "opp": (hexrgb("#e2543f"), 1.0, "os adversários: os seus passos simulados vêm de uma tabela")}


def font(size, bold=False):
    from PIL import ImageFont
    return ImageFont.truetype(FONT.format("Bold" if bold else "Regular"), size)


def replay(game):
    """Each turn's board as the rider who filled each cell (-1 free), the heads and who is alive, turn 0 first."""
    from tron.optimized.rules import nb_step
    n = game["n"]
    starts = np.asarray(game["starts"], np.int64)
    heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = np.ascontiguousarray(starts[:, 2], np.int8)
    board = np.zeros((n, n), np.uint8)
    owner = np.full((n, n), -1, np.int16)
    board[heads[:, 0], heads[:, 1]] = 1
    owner[heads[:, 0], heads[:, 1]] = np.arange(len(heads))
    alive, death = np.ones(len(heads), np.bool_), np.full(len(heads), -1, np.int32)
    out = [(owner.copy(), heads.copy(), alive.copy())]
    for t, row in enumerate(game["moves"]):
        if alive.sum() == 0:
            break
        nb_step(board, heads, heading, alive, death, t, np.asarray(row, np.int32))
        for i in np.flatnonzero(alive):
            if owner[heads[i, 0], heads[i, 1]] < 0:
                owner[heads[i, 0], heads[i, 1]] = i
        out.append((owner.copy(), heads.copy(), alive.copy()))
    return out


class Clip:
    """What one clip shows: its turns (spans of (first, last, seconds)), its layers, its texts and its panel."""

    def __init__(self, name, spans, layers=(), title="", lines=(), panel=None, stat="", final=None):
        self.name, self.spans, self.layers, self.title = name, spans, layers, title
        self.lines, self.panel, self.stat, self.final = lines, panel, stat, final

    def turns(self):
        for a, b, sec in self.spans:
            k = max(1, int(round(sec * FPS)))
            for i in range(k):
                yield int(round(a + (b - a) * i / max(1, k - 1)))


def board_image(state, maps, layers, me):
    owner, heads, alive = state
    n = owner.shape[0]
    img = np.empty((n, n, 3), np.float32)
    img[:] = FREE
    for key in layers:                                   # the heats, under the trails
        if key in ("heads", "opp") or key not in maps:
            continue
        colour, top, _ = LAYER[key]
        a = np.zeros(n * n, np.float32)
        for cell, lv in maps[key]:
            a[cell] = top * lv / 8
        a = a.reshape(n, n)[..., None]
        img = img * (1 - a) + np.asarray(colour, np.float32) * a
    trail = owner >= 0
    col = np.asarray(PALETTE, np.float32)[np.where(trail, owner, 0) % len(PALETTE)]
    col = col * 0.55 + np.asarray(BG, np.float32) * 0.45           # the others' trails, softened
    col[owner == me] = US
    img[trail] = col[trail]
    if "ext" in layers and "ext" in maps:                # the blocks also over the trails, lightly
        colour, top, _ = LAYER["ext"]
        a = np.zeros(n * n, np.float32)
        for cell, lv in maps["ext"]:
            a[cell] = 0.35 * top * lv / 8
        a = a.reshape(n, n)[..., None]
        img = img * (1 - a) + np.asarray(colour, np.float32) * a
    big = np.repeat(np.repeat(img, CELL, 0), CELL, 1).astype(np.uint8)
    if "win" in layers and "win" in maps:                # the window's edge
        m = np.zeros(n * n, bool)
        m[[c for c, _ in maps["win"]]] = True
        m = m.reshape(n, n)
        edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        e = np.repeat(np.repeat(edge, CELL, 0), CELL, 1)
        big[e] = LAYER["win"][0]
    return big


def draw_marks(d, state, maps, layers, me):
    owner, heads, alive = state
    ring = lambda r, c, rad, colour, w: d.ellipse([BX + c * CELL + CELL / 2 - rad, BY + r * CELL + CELL / 2 - rad,
                                                   BX + c * CELL + CELL / 2 + rad, BY + r * CELL + CELL / 2 + rad],
                                                  outline=colour, width=w)
    if "heads" in layers and "heads" in maps:
        for cell, _ in maps["heads"]:
            ring(cell // 128, cell % 128, 11, LAYER["heads"][0], 3)
    if "opp" in layers:
        for i in np.flatnonzero(alive):
            if i != me:
                ring(heads[i, 0], heads[i, 1], 11, LAYER["opp"][0], 3)
    if alive[me]:
        r, c = heads[me]
        d.ellipse([BX + c * CELL - 6, BY + r * CELL - 6, BX + c * CELL + CELL + 6, BY + r * CELL + CELL + 6],
                  fill=US, outline=FG, width=3)


def wrap(d, text, f, width):
    out, line = [], ""
    for w in text.split():
        t = (line + " " + w).strip()
        if d.textlength(t, font=f) > width and line:
            out.append(line)
            line = w
        else:
            line = t
    return out + [line] if line else out


def bars(d, y, title, p, played, colour):
    d.text((PX, y), title, font=font(26, True), fill=FG)
    y += 44
    for m in range(3):
        d.text((PX, y + 4), MOVES[m], font=font(24), fill=FG)
        x0, w = PX + 170, 480
        d.rectangle([x0, y + 6, x0 + w, y + 34], fill=LINE)
        d.rectangle([x0, y + 6, x0 + int(w * float(p[m])), y + 34], fill=colour)
        d.text((x0 + w + 14, y + 4), f"{float(p[m]):.2f}".replace(".", ","), font=font(24), fill=FG)
        if m == played:
            d.rectangle([PX - 12, y, PX - 4, y + 40], fill=US)
        y += 48
    return y + 16


def seeds_panel(d, y, nums, i):
    each, mean, prior, k, played = nums["each"][i], nums["mean"][i], nums["prior"][i], nums["k"][i], nums["played"][i]
    d.text((PX, y), "as 20 MLPs (um ponto cada), a média e a raiz", font=font(26, True), fill=FG)
    y += 48
    x0, w = PX + 170, 480
    for m in range(3):
        d.text((PX, y + 22), MOVES[m], font=font(24), fill=FG)
        d.line([x0, y + 20, x0 + w, y + 20], fill=LINE, width=2)
        for s in range(each.shape[0]):
            x = x0 + w * float(each[s, m])
            yy = y + 8 + (s % 4) * 6
            d.ellipse([x - 5, yy - 5 + 4, x + 5, yy + 5 + 4], fill=hexrgb("#8a4fc4"))
        d.rectangle([x0, y + 46, x0 + int(w * float(mean[m])), y + 60], fill=hexrgb("#8a4fc4"))
        d.rectangle([x0, y + 64, x0 + int(w * float(prior[m])), y + 78], fill=ACCENT)
        d.text((x0 + w + 14, y + 40), f"{float(mean[m]):.2f}".replace(".", ","), font=font(20), fill=hexrgb("#8a4fc4"))
        d.text((x0 + w + 14, y + 62), f"{float(prior[m]):.2f}".replace(".", ","), font=font(20), fill=ACCENT)
        if m == played:
            d.rectangle([PX - 12, y + 10, PX - 4, y + 80], fill=US)
        y += 100
    d.rectangle([PX, y, PX + 18, y + 12], fill=hexrgb("#8a4fc4"))
    d.text((PX + 26, y - 8), "média das 20", font=font(20), fill=MUTED)
    d.rectangle([PX + 200, y, PX + 218, y + 12], fill=ACCENT)
    d.text((PX + 226, y - 8), f"raiz: net1 + média, k = {float(k):.2f}".replace(".", ","), font=font(20), fill=MUTED)
    return y + 40


def frame(clip, t, states, turns, nums, index, game, me, captions):
    from PIL import Image, ImageDraw
    state = states[min(t, len(states) - 1)]
    maps = turns.get(t, {}).get("maps", {})
    img = Image.new("RGB", (W, H), BG)
    img.paste(Image.fromarray(board_image(state, maps, clip.layers, me)), (BX, BY))
    d = ImageDraw.Draw(img)
    draw_marks(d, state, maps, clip.layers, me)
    d.rectangle([BX - 1, BY - 1, BX + 128 * CELL, BY + 128 * CELL], outline=LINE, width=2)
    y = 40
    if captions and clip.title:
        for ln in wrap(d, clip.title, font(40, True), W - PX - 40):
            d.text((PX, y), ln, font=font(40, True), fill=FG)
            y += 54
        y += 6
        for text in clip.lines:
            for ln in wrap(d, text, font(26), W - PX - 40):
                d.text((PX, y), ln, font=font(26), fill=MUTED)
                y += 36
            y += 8
        y += 12
    for key in clip.layers:
        colour, _, words = LAYER[key]
        if key in ("heads", "opp"):
            d.ellipse([PX, y + 4, PX + 26, y + 30], outline=colour, width=3)
        else:
            d.rectangle([PX, y + 4, PX + 26, y + 30], fill=colour)
        for j, ln in enumerate(wrap(d, words, font(24), W - PX - 80)):
            d.text((PX + 40, y + j * 32), ln, font=font(24), fill=FG)
        y += 32 * len(wrap(d, words, font(24), W - PX - 80)) + 10
    y += 14
    i = index.get(t)
    if clip.panel and i is not None:
        if clip.panel == "net1":
            y = bars(d, y, "o que a net1 propõe", nums["p_net"][i], nums["played"][i], ACCENT)
        elif clip.panel == "mlp":
            y = bars(d, y, "o que a MLP propõe", nums["each"][i][0], nums["played"][i], hexrgb("#8a4fc4"))
        elif clip.panel == "seeds":
            y = seeds_panel(d, y, nums, i)
        d.rectangle([PX - 12, y, PX - 4, y + 22], fill=US)
        d.text((PX + 6, y - 4), "a jogada feita", font=font(20), fill=MUTED)
        y += 40
    if captions and clip.stat:
        for ln in wrap(d, clip.stat, font(30, True), W - PX - 40):
            d.text((PX, y), ln, font=font(30, True), fill=hexrgb("#1f7a3d"))
            y += 42
    terr = len(maps.get("terr", [])) if "terr" in clip.layers else 0
    turn_line = f"turno {t}" + (f" · território: {terr} células" if terr else "")
    d.text((PX, H - 60), turn_line, font=font(22), fill=MUTED)
    if clip.final and t >= clip.final[0]:
        d.rounded_rectangle([BX + 312, BY + 432, BX + 712, BY + 592], 18, fill=BG, outline=US, width=5)
        tw = d.textlength(clip.final[1], font=font(64, True))
        d.text((BX + 512 - tw / 2, BY + 462), clip.final[1], font=font(64, True), fill=FG)
    return img


def clips(nums, last):
    """The script's steps, their turns chosen in this game: the territory mid-game, the net1 and the MLP in the opening
    (where the MLP leans hardest, k 1.5), the seeds where they disagree most in the opening, the end."""
    spread = (nums["each"].max(1) - nums["each"].min(1)).max(1)
    early = nums["turn"] < 400
    w = int(nums["turn"][early][np.argmax(spread[early])])          # the seeds' widest disagreement in the opening
    return [Clip("1_intro", [(0, 500, 6)], (), "Do MCTS ao agente submetido",
                 ["Uma partida oficial (5 Dez, 16 equipas). O nosso rider é o dourado."]),
            Clip("2_territorio", [(300, 420, 7)], ("terr",), "1 · MCTS com uma folha de território",
                 ["Cada simulação acaba numa folha que conta o território: as células a que chegamos primeiro."]),
            Clip("4_net1", [(120, 190, 11)], ("win",), "2 · A net1 guia a procura",
                 ["Uma rede treinada nas próprias procuras (Expert Iteration) diz por onde começar. Só vê esta janela."],
                 panel="net1"),
            Clip("5_adversarios", [(200, 300, 7)], ("opp",), "3 · Os adversários simulados",
                 ["Dentro da procura, os passos dos adversários vêm de uma tabela do que os riders realmente fazem "
                  "(seguir em frente ou virar), e não da nossa rede."],
                 stat="a tabela à frente da rede: +1,13 lugares por partida"),
            Clip("6_mlp", [(40, 130, 13)], ("win", "ext", "heads"), "4 · Uma MLP que vê o tabuleiro inteiro",
                 ["Perto em detalhe, longe em blocos. Dá as probabilidades à raiz (misturada com a net1) e a todos os "
                  "nós da árvore."], panel="mlp"),
            Clip("7_sementes", [(w - 20, w + 8, 9), (w + 8, w + 8, 4)], ("win",), "5 · A média de 20 MLPs na raiz",
                 ["20 redes treinadas da mesma forma, só muda a semente. Onde discordam, a média decide."],
                 panel="seeds", stat="+0,89 lugares por partida (163 pares)"),
            Clip("8_final", [(last - 120, last, 3), (last, last, 3)], (), "O resultado nesta partida", [],
                 final=(last, "2.º lugar"))]


def solver_clips(game, turns, last):
    """The solver, from a game where we were sealed early with a large region (30 Nov n.º 5, 1st place)."""
    sealed = sorted(t for t, u in turns.items() if u["maps"].get("room"))
    s0, s1 = sealed[0], sealed[-1]
    return [Clip("3_solver", [(s0 - 30, s0, 2), (s0, s1, 5)], ("terr", "room"), "Isolados: o solver enche a região",
                 ["Outra partida oficial (30 Nov, 1.º lugar): sem ninguém que nos alcance, o solver enche a região "
                  "até ao fim."])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("view")
    ap.add_argument("out")
    ap.add_argument("--only")
    ap.add_argument("--solver", action="store_true", help="the solver's clip from this game (no numbers needed)")
    ap.add_argument("--clean", action="store_true", help="no titles, lines or stats: the layers' legend and panels only")
    a = ap.parse_args()
    game, turns = load(Path(a.view))
    nums = {} if a.solver else dict(np.load(a.view + "_numbers.npz"))
    index = {int(t): i for i, t in enumerate(nums.get("turn", []))}
    me = game["subject"]
    states = replay(game)
    last = len(states) - 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for clip in (solver_clips(game, turns, last) if a.solver else clips(nums, last)):
        if a.only and a.only != clip.name:
            continue
        name = clip.name + ("_limpo" if a.clean else "")
        ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                               f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf",
                               "18", "-preset", "medium", str(out / f"{name}.mp4")], stdin=subprocess.PIPE)
        ts = list(clip.turns())
        for j, t in enumerate(ts):
            img = frame(clip, t, states, turns, nums, index, game, me, not a.clean)
            ff.stdin.write(img.tobytes())
            if j == len(ts) * 2 // 3:
                img.save(out / f"{name}.png")
        ff.stdin.close()
        ff.wait()
        print(name, len(ts) / FPS, "s", flush=True)


if __name__ == "__main__":
    main()
