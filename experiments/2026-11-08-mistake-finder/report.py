"""Writes report.html: where our net gets trapped, which traps were escapable, and real games as animations.

    python report.py        # reads results/, replays the source games, writes report.html

The source games (the loop's self-play games, generations 1 and 2) are outside the repo: TRON_GAMES=folder with
loop_gen1/ and gen2_games/ (default ~/lab-iacd-data).
"""

import gzip
import json
import os
import statistics as st
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.gameview import frames, key, page, player, rider_colours, budgets_of  # noqa: E402

LIB = Path(os.environ.get("TRON_GAMES", Path.home() / "lab-iacd-data"))
RES = HERE / "results"
MOVE = {0: "em frente", 1: "esquerda", 2: "direita"}
CROP = 48


def rows(name):
    path = RES / name
    opener = gzip.open if name.endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def game(seed):
    folder = LIB / ("loop_gen1" if seed < 2_000_000 else "gen2_games")
    with np.load(folder / f"seed_{seed}.npz") as d:
        return d["moves"].astype(np.int8), d["final_ranks"].copy()


def codes(lines):
    return np.array([[{"F": 0, "L": 1, "R": 2}.get(c, 0) for c in row] for row in lines], np.int8)


def heads_at(seed, moves, turn):
    from agents.mcts.train.board import replay
    for t, board, heads, heading, alive in replay(seed, moves[:turn + 1], 128):
        if t == turn:
            return heads.copy(), alive.copy()
    raise ValueError(turn)


def state(seed, moves, turn):
    """(board, heads, heading, alive) before turn `turn` is played (copies)."""
    from agents.mcts.train.board import replay
    for t, board, heads, heading, alive in replay(seed, moves[:turn + 1], 128):
        if t == turn:
            return board.copy(), heads.copy(), heading.copy(), alive.copy()
    raise ValueError(turn)


def move_cell(heads, heading, me, move):
    """The cell rider `me` enters with `move` (0 forward, 1 left, 2 right)."""
    from tron.encoding import DC, DR, TURN
    h = (int(heading[me]) + int(TURN[move])) % 4
    return ((int(heads[me, 0]) + int(DR[h])) % 128) * 128 + (int(heads[me, 1]) + int(DC[h])) % 128


def region_cells(seed, moves, turn, me):
    """The cells of rider `me`'s region before turn `turn`."""
    from tron.optimized.fill import nb_region
    board, heads, _, _ = state(seed, moves, turn)
    return [int(x) for x in np.flatnonzero(nb_region(board, int(heads[me, 0]), int(heads[me, 1])).ravel())]


def head_cell(heads, me):
    return int(heads[me, 0]) * 128 + int(heads[me, 1])


def nearest(heads, alive, me, k=2):
    d = [(min(abs(int(heads[j, 0]) - int(heads[me, 0])), 128 - abs(int(heads[j, 0]) - int(heads[me, 0])))
          + min(abs(int(heads[j, 1]) - int(heads[me, 1])), 128 - abs(int(heads[j, 1]) - int(heads[me, 1]))), j)
         for j in range(len(alive)) if j != me and alive[j]]
    return [j for _, j in sorted(d)[:k]]


def clip(seed, moves, me, centre_turn, first, last, notes, caption, others=None, events=None):
    """A window of the game around rider `me`'s head at `centre_turn`: `me` blue, the two nearest opponents there
    orange and purple (the ones the escape tests simulate), every other rider its own paler colour."""
    heads, alive = heads_at(seed, moves, centre_turn)
    near = others if others is not None else nearest(heads, alive, me)
    with np.load(LIB / ("loop_gen1" if seed < 2_000_000 else "gen2_games") / f"seed_{seed}.npz") as d:
        budgets = budgets_of(d)
    colours = rider_colours(budgets, {me: "us", **{j: c for j, c in zip(near, ("them", "k4"))}})
    r0, c0 = (int(heads[me, 0]) - CROP // 2) % 128, (int(heads[me, 1]) - CROP // 2) % 128
    data = frames(seed, moves, 128, first=max(0, first), last=last)
    legend = " · ".join([key("us", f"o rider {me}")] + [key(c, f"rider {j}") for j, c in zip(near, ("them", "k4"))]
                        + ["os outros riders, cada um na sua cor (nestas partidas todos procuram 800 iterações)"])
    span = last - max(0, first)
    return player(data, crop=(r0, c0, CROP, CROP), colours=colours, notes=notes, tick_ms=180 if span <= 120 else 60, events=events,
                  per_tick=max(1, span // 300),
                  caption=f"{caption} Semente {seed}, turnos {max(0, first)}–{last}, janela de {CROP}×{CROP} à volta "
                          f"do rider no turno {centre_turn}. {legend}")


def pair(label, title, why):
    """The real game and the rescued one, from 20 turns before the decisive turn to 20 turns after the seal."""
    seed, me, t, seal = label["seed"], label["rider"], label["mistake_turn"], label["seal"]
    moves, final = game(seed)
    run = next(r for r in label["runs"] if r["escaped"])
    rescued = np.concatenate([moves[:t], codes(run["moves"])])
    last = t + len(run["moves"])
    played, lab = MOVE[label["played"]], MOVE[label["label"]]
    _, hd, hg, _ = state(seed, moves, t)
    bad, good = move_cell(hd, hg, me, label["played"]), move_cell(hd, hg, me, label["label"])
    decision = {"turn": t, "short": "a decisão", "bad": [bad], "good": [good], "focus": [head_cell(hd, me)],
                "label": f"a decisão: a rede joga {played} (vermelho); a fuga era {lab} (verde)"}
    sealed = {"turn": seal, "short": "o fecho", "area": region_cells(seed, moves, seal, me), "span": 60,
              "label": f"fechado: a região a azul tem {label['region']} células e mais ninguém entra"}
    real_events = [decision, sealed]
    real = clip(seed, moves, me, t, t - 20, len(moves), events=real_events, notes={t - 20: "A partida real.", t: f"Turno {t} (decisivo): a rede joga {played}.",
                 seal: f"Turno {seal}: fechado numa região de {label['region']} células (lugar final {final[me]:g} de 17).",
                 len(moves): f"Turno {len(moves)}: fim da partida."},
                caption="<b>Real, até ao fim da partida.</b>")
    teacher = {"minimax": "o minimax paranoico", "mcts": "a procura MCTS sem rede"}[label["teacher"]]
    escape = {"turn": t, "short": "a fuga", "good": [good], "focus": [head_cell(hd, me)],
              "label": f"a fuga: joga {lab} (verde) em vez de {played}"}
    _, he, _, _ = state(seed, rescued, last - 1)
    out = {"turn": last - 1, "short": "escapou", "focus": [head_cell(he, me)], "span": 5,
           "label": "escapou: vivo numa região de 500 células ou mais (o círculo marca a cabeça)"}
    fixed = clip(seed, rescued, me, t, t - 20, last,
                 {t - 20: "A mesma partida até ao turno decisivo.",
                  t: f"Turno {t}: joga {lab} (o rótulo); depois {teacher} por 20 jogadas, depois a rede.",
                  t + 20: "Os 2 adversários mais próximos procuram com a rede (3 200 iterações); os outros repetem a partida real.",
                  last: f"Turno {last}: vivo, numa região de pelo menos 500 células."},
                 "<b>Resgatada.</b> A repetição guardada acaba aqui: o teste de fuga joga até 20 turnos depois do fecho "
                 "original, e o resto não foi jogado.", events=[escape, out])
    return (f"<h3>{title}</h3><p>{why} Semente {seed}, rider {me}: decisão no turno {t}, fecho no turno {seal} "
            f"({label['before_seal']} turnos depois), região {label['region']} células. A rede jogou <b>{played}</b>; "
            f"a fuga confirmada é <b>{lab}</b> (encontrada por {teacher}; escapou nas {sum(r['escaped'] for r in label['runs'])} "
            f"repetições com adversários fortes).</p>{real}{fixed}")


def summary_table():
    out = ["<div class='scroll'><table><tr><th>fonte</th><th>eventos de armadilha</th><th>em partidas</th>"
           "<th>perdidos mesmo 256 turnos antes</th><th>com fuga</th><th>erro real (jogada ≠ fuga)</th>"
           "<th>jogou a fuga e mesmo assim foi fechado</th></tr>"]
    tot = Counter()
    for name, label in (("mistake_loop_gen1.jsonl.gz", "geração 1 (100 partidas)"),
                        ("mistake_loop_desktop.jsonl.gz", "geração 2, desktop"),
                        ("mistake_loop_laptop.jsonl.gz", "geração 2, portátil (1)"),
                        ("mistake_loop_laptop2.jsonl.gz", "geração 2, portátil (2)")):
        r = rows(name)
        found = [x for x in r if not x["lost_early"]]
        real = [x for x in found if x["label"] != x["played"]]
        c = Counter(events=len(r), games=len({x["seed"] for x in r}), lost=len(r) - len(found), found=len(found),
                    real=len(real), closed=len(found) - len(real))
        tot.update(c)
        out.append(f"<tr><td>{label}</td>" + "".join(f"<td>{c[k]}</td>" for k in ("events", "games", "lost", "found", "real", "closed")) + "</tr>")
    out.append("<tr><td><b>total</b></td>" + "".join(f"<td><b>{tot[k]}</b></td>" for k in ("events", "games", "lost", "found", "real", "closed")) + "</tr>")
    return "".join(out) + "</table></div>", tot


def robust_table(rob):
    c = Counter(x["tag"] for x in rob)
    return (f"<div class='scroll'><table><tr><th>resultado</th><th>rótulos</th><th>o que quer dizer</th></tr>"
            f"<tr><td class='do'>robusto</td><td>{c['robust']}</td><td>escapa nas 3 repetições com os 2 adversários mais próximos a procurar</td></tr>"
            f"<tr><td>frágil</td><td>{c['fragile']}</td><td>escapa em 1 ou 2 das 3</td></tr>"
            f"<tr><td class='no'>exploração</td><td>{c['exploit']}</td><td>não escapa em nenhuma: a fuga dependia de adversários descuidados</td></tr>"
            "</table></div>")


def blunder_table():
    r = rows("blunder_labels.jsonl")
    out = ["<div class='scroll'><table><tr><th>rede</th><th>posições em que treinou (N1L)</th><th>posições de teste</th></tr>"]
    for net, name in (("net1", "net1, a rede submetida"), ("N1R", "net1 retreinada, sem rótulos (N1R)"), ("N1L", "+ rótulos de fuga (N1L)")):
        cells = []
        for test in (False, True):
            g = [x for x in r if (x["seed"] % 5 == 0) == test]
            hits = [m == x["label"] for x in g for m in x["moves"].get(f"{net}@-0", [])]
            cells.append(f"{sum(hits)} de {len(hits)} ({len(g)} rótulos)")
        out.append(f"<tr><td>{name}</td><td>{cells[0]}</td><td>{cells[1]}</td></tr>")
    return "".join(out) + "</table></div>"


def trapper_section():
    ev = rows("trap_events.jsonl")
    seals = {(x["seed"], x["rider"], x["seal"]): x for x in rows("selfseal_scan.jsonl.gz")}
    closed = [x for x in ev if x["kind"] == "closed"]
    other = [x for x in ev if x["kind"] != "closed"]
    strict = Counter(seals.get((x["seed"], x["rider"], x["seal"]), {}).get("kind", "?") for x in other)
    ex = min((x for x in closed if x["seed"] >= 2_000_000), key=lambda x: (x["region"] < 5, -x["region"] if x["region"] < 40 else x["region"]))
    moves, final = game(ex["seed"])
    s, me, j = ex["seal"], ex["rider"], ex["closers"][0]
    _, h1, _, _ = state(ex["seed"], moves, s - 1)
    pocket = region_cells(ex["seed"], moves, s, me)
    plug = {"turn": s - 1, "short": "a passagem tapada", "bad": [head_cell(h1, j)], "area": pocket, "span": 1,
            "label": f"o rider {j} (laranja) entra na única saída (vermelho) da bolsa onde está o rider {me} (a azul)"}
    shut = {"turn": s, "short": "fechado", "area": pocket, "span": 60,
            "label": f"o rider {me} fica isolado: {ex['region']} células, mais ninguém entra"}
    anim = clip(ex["seed"], moves, me, s - 2, s - 30, len(moves), events=[plug, shut], notes=
                {s - 30: f"O rider {me} (azul) ainda está ligado ao resto do tabuleiro.",
                 s - 2: f"Turno {s - 2}: o rider {j} (laranja) entra na passagem e tapa-a ({MOVE['FLR'.index(ex['moves'][0])]}).",
                 s: f"Turno {s}: o rider {me} fica isolado numa região de {ex['region']} células.",
                 len(moves): f"Turno {len(moves)}: fim da partida (lugar final do rider {me}: {final[me]:g} de 17)."},
                caption="<b>Quem fecha</b>, até ao fim da partida.", others=[j])
    return f"""
<p>Em {len(ev)} eventos (fora das partidas de teste) a nossa rede jogou a fuga e mesmo assim ficou fechada. Quem
fechou: num rider isolado no turno s, procura-se o adversário cuja cabeça entrou, no turno s−2→s−1, numa casa da
região do rider que confina com a região fechada (tapou a passagem; o fecho só conta no turno s, quando essa cabeça
sai de lá). <code>trap_build.py</code>:</p>
<ul><li><b>{len(closed)}</b> fechados por um adversário: a jogada desse adversário no turno s−2 é um exemplo de fecho
(com o mesmo peso que um rótulo de fuga, para a rede N1LT da receita da geração 3).</li>
<li><b>{len(other)}</b> sem adversário a tapar. Com o teste estrito da secção 6 (aplicar só a nossa jogada):
{strict.get('own', 0)} são de facto a nossa própria jogada a cortar a região, {strict.get('opponent', 0)} são um
adversário cuja cabeça estava na passagem e saiu{f", {strict['?']} sem correspondência" if strict.get('?') else ""}.</li></ul>
{anim}"""


def selfseal_section():
    r = rows("selfseal_scan.jsonl.gz")
    games = len({x["seed"] for x in r})
    own = [x for x in r if x["kind"] == "own"]

    def cls(x):
        best = max(x["alts"], key=lambda a: a["region"], default=None)
        if best is None:
            return "sem outra jogada legal"
        if best["region"] <= x["region"]:
            return "escolheu o lado maior"
        return "havia um lado maior, também fechado (erro provado)" if best["sealed"] else "havia um lado maior, aberto aos adversários"
    c = Counter(cls(x) for x in own)
    table = ("<div class='scroll'><table><tr><th>fecho pela própria jogada</th><th>casos</th><th>por partida</th></tr>"
             + "".join(f"<tr><td>{k}</td><td>{v}</td><td>{num(v / games)}</td></tr>" for k, v in c.most_common())
             + "</table></div>")
    cands = [x for x in own if cls(x).endswith("aberto aos adversários") and x["lost"] and 10 <= x["region"] <= 40
             and x["seed"] >= 2_000_000 and max(a["region"] for a in x["alts"]) > 2000]
    ex = min(cands, key=lambda x: (x["survived_after"], x["seed"]))
    moves, final = game(ex["seed"])
    s, me = ex["seal"], ex["rider"]
    alt = max(ex["alts"], key=lambda a: a["region"])
    played = moves[s - 1][me]
    _, hs, gs, _ = state(ex["seed"], moves, s - 1)
    cut = {"turn": s - 1, "short": "o auto-fecho", "bad": [move_cell(hs, gs, me, int(played))],
           "good": [move_cell(hs, gs, me, "FLR".index(alt["move"]))], "focus": [head_cell(hs, me)],
           "label": f"joga {MOVE[int(played)]} (vermelho) e fecha-se; {MOVE['FLR'.index(alt['move'])]} (verde) dava para "
                    f"uma zona de {alt['region']} células, ainda aberta"}
    pocket = {"turn": s, "short": "a bolsa", "area": region_cells(ex["seed"], moves, s, me), "span": ex["survived_after"] + 1,
              "label": f"a bolsa que escolheu: {ex['region']} células"}
    anim = clip(ex["seed"], moves, me, s - 1, s - 25, len(moves), events=[cut, pocket], notes=
                {s - 25: f"O rider {me} (azul) ainda partilha o espaço com os vizinhos.",
                 s - 1: f"Turno {s - 1}: joga {MOVE[int(played)]} e fecha-se a si próprio numa região de {ex['region']} células; "
                        f"{MOVE['FLR'.index(alt['move'])]} entrava numa zona de {alt['region']} células ainda aberta aos adversários.",
                 s + ex["survived_after"]: f"Turno {s + ex['survived_after']}: morre (lugar final {final[me]:g} de 17).",
                 len(moves): f"Turno {len(moves)}: fim da partida."},
                caption="<b>Auto-fecho</b>, até ao fim da partida.")
    return games, len(r), len(own), table, anim, ex


def num(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def main():
    summary, tot = summary_table()
    rob = rows("robust_gen1.jsonl.gz") + rows("robust_gen2.jsonl.gz")
    robust = sorted((x for x in rob if x["tag"] == "robust"), key=lambda x: x["before_seal"])
    by_seed = {(x["seed"], x["rider"]): x for x in robust}
    short, medium, far = by_seed[(2000028, 6)], by_seed[(2000004, 3)], by_seed[(1000001, 2)]
    before = sorted(x["before_seal"] for x in robust)
    teachers = Counter(x["teacher"] for x in robust)

    exploit = next(x for x in rob if (x["seed"], x["rider"]) == (2000013, 6))
    finder = next(r for r in rows("mistake_loop_desktop.jsonl.gz") if (r["seed"], r["rider"], r["seal"]) == (2000013, 6, exploit["seal"]))
    t = exploit["mistake_turn"]
    esc = next(r for r in finder["tested"][str(t)]["runs"] if r["escaped"])
    fail = exploit["runs"][0]
    moves, final = game(2000013)
    first_line = np.concatenate([moves[:t], codes(esc["moves"])])
    strong_line = np.concatenate([moves[:t], codes(fail["moves"])])
    _, hx, gx, _ = state(2000013, moves, t)
    jump = {"turn": t, "short": "a jogada", "good": [move_cell(hx, gx, 6, exploit["label"])], "focus": [head_cell(hx, 6)],
            "label": f"a mesma jogada nos dois testes: {MOVE[exploit['label']]} (verde)"}
    ex_a = clip(2000013, first_line, 6, t, t - 15, t + len(esc["moves"]),
                {t: f"Turno {t}: joga {MOVE[exploit['label']]}; os 2 adversários mais próximos jogam a jogada de topo da rede, sem procurar.",
                 t + len(esc["moves"]): "Escapou: vivo numa região de pelo menos 500 células; o detetor marcou esta jogada como fuga."},
                "<b>Teste do detetor</b> (acaba onde o teste acaba).", events=[jump])
    _, hf, _, af = state(2000013, strong_line, t + len(fail["moves"]) - 1)
    caught = {"turn": t + len(fail["moves"]) - 1, "short": "não escapou", "focus": [head_cell(hf, 6)], "span": 5,
              "area": region_cells(2000013, strong_line, t + len(fail["moves"]) - 1, 6),
              "label": "com os adversários a procurar, não escapou"}
    ex_b = clip(2000013, strong_line, 6, t, t - 15, t + len(fail["moves"]),
                {t: f"Turno {t}: a mesma jogada; agora os 2 adversários mais próximos procuram (3 200 iterações).",
                 t + len(fail["moves"]): "Não escapou (não acaba vivo numa região de 500 células ou mais), nem nas outras 2 "
                                         "repetições: o rótulo é uma exploração e não entra no banco de erros."},
                "<b>Teste de robustez</b> (acaba onde o teste acaba).", events=[jump, caught])

    trap = trapper_section()
    games, seals, own, ss_table, ss_anim, ss_ex = selfseal_section()

    body = f"""
<p class="lead">Quando a nossa rede fica fechada numa região pequena, onde estava o erro? Este detetor volta atrás na
partida, procura o último turno a partir do qual ainda havia fuga, e guarda a jogada que escapa: um <b>rótulo</b>.
Os rótulos servem de teste (o <b>banco de erros</b>) e, se ajudarem, de dados de treino.</p>

<h2>1. Definições</h2>
<ul>
<li><b>Evento de armadilha:</b> um rider fica isolado (nenhum adversário vivo toca a sua região) numa região de menos
de 50 células.</li>
<li><b>Teste de fuga a partir do turno t:</b> o rider é jogado por um professor forte (a procura MCTS sem rede com
6 400 iterações, 2 sementes; ou o minimax paranoico de <code>agents/mm_paranoid</code>, 0,75 s por jogada) durante 20
jogadas, depois pela jogada de topo da rede; os 2 adversários mais próximos jogam a jogada de topo da rede; os outros
repetem a partida real. <b>Escapou</b> = vivo, 20 turnos depois do fecho original, numa região de pelo menos 500
células.</li>
<li><b>Turno decisivo t*:</b> o último turno a partir do qual há fuga. Procura-se 2, 4, 8, … até 256 turnos antes do
fecho e depois por bisseção. A primeira jogada da fuga em t* é o rótulo.</li>
<li><b>Robusto:</b> repete-se a fuga com os 2 adversários mais próximos a <i>procurar</i> (MCTS com a rede, 3 200
iterações), 3 sementes. Só os rótulos que escapam nas 3 vão para o banco de erros.</li>
</ul>

<h2>2. Quantos erros há</h2>
<p>Partidas de autojogo do ciclo (os 17 riders são a nossa rede):</p>
{summary}
<ul>
<li><b>A maioria dos eventos ({tot['lost']} de {tot['events']}) já estava perdida 256 turnos antes:</b> o detetor não
encontra fuga em nenhum turno que testa. O erro, se existe, está mais atrás ou não é uma jogada só.</li>
<li><b>Em {tot['closed']} dos {tot['found']} eventos com fuga, a rede jogou a jogada certa</b> e ficou fechada mais
tarde: o erro não está no turno decisivo (secção 5).</li>
<li><b>Os erros reais estão longe do fecho:</b> nos {len(robust)} rótulos robustos, o turno decisivo fica em mediana
{st.median(before):g} turnos antes do fecho (de {before[0]} a {before[-1]}). Professor que encontrou a fuga:
minimax {teachers['minimax']}, MCTS sem rede {teachers['mcts']}.</li>
</ul>

<h2>3. Três erros, a partida real e a resgatada</h2>
<p>Cada par mostra a mesma janela da partida: em cima o que aconteceu, em baixo a partida repetida desde o turno
decisivo com a fuga. As cores marcam o rider fechado e os 2 adversários mais próximos no turno decisivo (os que a
repetição faz procurar).</p>
{pair(short, "Decidido 1 turno antes do fecho", "O caso mais curto: a passagem fecha-se no turno seguinte.")}
{pair(medium, "Decidido 25 turnos antes do fecho (a mediana)", "O caso típico: a jogada decisiva parece inofensiva; o fecho só chega 25 turnos depois.")}
{pair(far, "Decidido 129 turnos antes do fecho", "Um dos mais longos: o rider fica do lado errado de uma zona que só se fecha muito mais tarde.")}

<h2>4. Porque é preciso o teste de robustez</h2>
<p>No teste de fuga os adversários próximos jogam a jogada de topo da rede, sem procurar: são previsíveis. Uma fuga
pode funcionar só por isso. Repetida com eles a procurar:</p>
{robust_table(rob)}
<p>Exemplo de exploração (semente 2000013, rider 6, decisão {exploit['before_seal']} turnos antes do fecho): o mesmo
turno, a mesma jogada, dois resultados.</p>
{ex_a}{ex_b}

<h2>5. O banco de erros</h2>
<p>Cada rede procura nas posições decisivas dos rótulos robustos com as definições do torneio (uma árvore, 4 000
iterações, 2 sementes) e conta-se quantas vezes escolhe a fuga. Os rótulos das partidas com semente divisível por 5
nunca entraram no treino (teste).</p>
{blunder_table()}
<p>A N1L acerta todas as posições em que treinou e quase nenhuma das outras: decorou as posições em vez de aprender o
padrão. Com 6 rótulos de teste a prova é fraca; as partidas emparelhadas da receita da geração 3 decidem se ajuda.</p>

<h2>6. Quem fecha: exemplos de fecho</h2>
{trap}

<h2>7. Auto-fechos</h2>
<p>Um rider que se fecha a si próprio: no turno s−1 a região tocava a cabeça de um adversário; aplicando <i>só</i> a
jogada do rider (os outros parados) deixa de tocar. <code>selfseal_scan.py</code> em {games} partidas do ciclo:
{seals} fechos, {own} pela própria jogada ({num(own / games)} por partida). Para cada um compara-se a jogada feita
com as outras jogadas legais:</p>
{ss_table}
<ul>
<li><b>Erros provados quase não existem:</b> escolher o menor de dois lados ambos fechados é um erro sem precisar de
simulação (ninguém entra em nenhum), e acontece praticamente nunca.</li>
<li><b>O caso comum é fechar-se numa bolsa ao lado de uma zona maior mas disputada.</b> Muitas vezes é a decisão
certa: uma zona aberta grande não vale nada se quatro riders lutarem por ela. Para saber quais são erros é preciso o
teste de fuga, com adversários.</li>
<li>Quase todos os riders acabam atrás de alguém, por isso "fechou-se e perdeu" não distingue erros de jogo normal.</li>
</ul>
<p>Um exemplo do caso comum (semente {ss_ex['seed']}, rider {ss_ex['rider']}): pode ou não ser um erro, e é isso que
o teste de fuga teria de decidir.</p>
{ss_anim}

<h2>8. Reproduzir</h2>
<ul>
<li><code>mistake_loop.py</code> (o detetor nas partidas do ciclo), <code>mistake.py</code> (a versão para
partidas do torneio interno), <code>mistake_lost.py</code> (segunda passagem pelos eventos perdidos),
<code>robust.py</code>, <code>blunder.py</code>, <code>proof.py</code> (o nível 1, minimax profundo),
<code>puzzle_run.py</code> (o puzzle da porta, <code>tron/puzzles.py</code>).</li>
<li>Para treino: <code>labels_build.py</code> (rótulos de fuga) e <code>trap_build.py</code> (exemplos de fecho);
<code>selfseal_scan.py</code> (auto-fechos).</li>
<li><code>results/</code>: cada evento com todas as linhas de teste (cada jogada de cada rider), comprimido.</li>
<li><code>python report.py</code> regenera esta página (precisa das partidas do ciclo: <code>TRON_GAMES=pasta</code>).</li>
</ul>
"""
    meta = "Detetor de erros · partidas de autojogo das gerações 1 e 2 · gerado por <code>report.py</code>"
    (HERE / "report.html").write_text(page("Onde a nossa rede erra", meta, body))
    print(f"report.html: {(HERE / 'report.html').stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
