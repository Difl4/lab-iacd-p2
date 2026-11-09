"""Writes report.html: what decides generation 3's recipe, the paired runs, and real games as animations.

    python report.py        # reads results/ and ../2026-11-08-training-budget/results/, writes report.html

The board-variant clips replay stored training games; their folder is LIB below (outside the repo, too large).
"""

import glob
import gzip
import itertools
import json
import math
import os
import statistics as st
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.gameview import frames, key, moves_from_record, page, player, training_clip  # noqa: E402

BUDGET = HERE.parent / "2026-11-08-training-budget" / "results"
LIB = Path(os.environ.get("TRON_GAMES", Path.home() / "lab-iacd-data"))
RUN1 = {"play": "A", "play_b": "H1", "play_c": "H2", "play_d": "H3"}
RUN3 = {"play": "net1", "play_b": "N1R", "play_c": "N1L"}
NAME = {
    "A": "800 em todas as jogadas (A)",
    "H1": "Caps: 40% completas (H1)",
    "H2": "Caps: mais na abertura (H2)",
    "H3": "Caps: 4 árvores × 400 (H3)",
    "greedy": "greedy_space (adversário fixo)",
    "net1": "net1, a rede submetida",
    "N1R": "net1 retreinada, sem rótulos (N1R)",
    "N1L": "+ rótulos de fuga (N1L)",
}
T975 = [(5, 2.571), (10, 2.228), (15, 2.131), (20, 2.086), (30, 2.042), (40, 2.021), (60, 2.000), (120, 1.980)]


def tcrit(df):
    return next((t for n, t in T975 if df <= n), 1.96)


def num(x, d=2, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace(".", ",").replace("-", "−")


def interval(diffs):
    m = st.mean(diffs)
    h = tcrit(len(diffs) - 1) * st.stdev(diffs) / math.sqrt(len(diffs))
    return m, m - h, m + h


def load_games(folder):
    out = []
    for f in sorted(glob.glob(str(folder / "seed_*.json.gz"))):
        with gzip.open(f, "rt") as fh:
            out.append(json.load(fh))
    return out


def arm_of(entry, names):
    key_ = entry.split(":")[1] if entry.startswith("agents.mcts.") else "greedy"
    return names.get(key_, key_)


def paired(games, names, base):
    """Per game each net's mean rank over its seats; per net the difference base - net, with its interval."""
    per_game, moves, slow, worst = [], 0, 0, 0.0
    for g in games:
        ranks = {}
        for entry, r in zip(g["lineup"], g["results"][0]):
            ranks.setdefault(arm_of(entry, names), []).append(r["rank"])
            moves += len(r["times"])
            slow += sum(t > 1.0 for t in r["times"])
            worst = max(worst, max(r["times"], default=0.0))
        per_game.append({k: st.mean(v) for k, v in ranks.items()})
    arms = sorted({k for g in per_game for k in g}, key=lambda a: (a == "greedy", a != base, a))
    rows = []
    for a in arms:
        mean_rank = st.mean(g[a] for g in per_game)
        diff = None if a == base else interval([g[base] - g[a] for g in per_game])
        rows.append((a, mean_rank, diff))
    return rows, len(per_game), moves, slow, worst


def rank_table(rows, base):
    out = ["<div class='scroll'><table><tr><th>rede</th><th>lugar médio</th>"
           f"<th>diferença para {NAME.get(base, base)} (&gt; 0 = melhor)</th><th>leitura</th></tr>"]
    for a, mean_rank, diff in rows:
        if diff is None:
            cell, read = "—", "base"
        else:
            m, lo, hi = diff
            cell = f"{num(m, sign=True)} [{num(lo, sign=True)}; {num(hi, sign=True)}]"
            read = ("<span class='do'>melhor (limite inferior &gt; 0)</span>" if lo > 0 else
                    "<span class='no'>pior (limite superior &lt; 0)</span>" if hi < 0 else "dentro do ruído")
        out.append(f"<tr><td>{NAME.get(a, a)}</td><td>{num(mean_rank)}</td><td>{cell}</td><td>{read}</td></tr>")
    return "".join(out) + "</table></div>"


def split_table():
    rows = [json.loads(line) for line in open(BUDGET / "label_splits.jsonl")]
    comp = {(r["seed"], r["turn"], r["rider"]): r["moves"] for r in map(json.loads, open(BUDGET / "budget_compet.jsonl"))}
    splits = sorted(rows[0]["moves"], key=lambda s: (int(s.split("x")[0]) * int(s.split("x")[1]), int(s.split("x")[0])))
    out = ["<div class='scroll'><table><tr><th>procura</th><th>iterações por jogada</th>"
           "<th>concorda consigo própria (4 sementes)</th><th>concorda com o agente do torneio</th></tr>"]
    for s in splits:
        selfa, ca = [], []
        for r in rows:
            m = r["moves"][s]
            selfa += [a == b for a, b in itertools.combinations(m, 2)]
            c = comp.get((r["seed"], r["turn"], r["rider"]))
            if c:
                ca += [a == b for a in m for b in c]
        k, b = s.split("x")
        out.append(f"<tr><td>{k} árvore{'s' if k != '1' else ''} × {b}</td><td>{int(k) * int(b):,}".replace(",", " ")
                   + f"</td><td>{num(sum(selfa) / len(selfa), 3)}</td><td>{num(sum(ca) / len(ca), 3)}</td></tr>")
    return "".join(out) + "</table></div>", len(rows)


def run1_game(games):
    """The run-1 game of median length, coloured by net."""
    games = sorted(games, key=lambda g: len(g["moves"][0]))           # tron.evaluate keeps one move list per game
    g = games[len(games) // 2]
    colours = {"play": "k1", "play_b": "k2", "play_c": "k3", "play_d": "k4"}
    cmap = {i: colours.get(e.split(":")[1], "k5") if e.startswith("agents.mcts.") else "k5" for i, e in enumerate(g["lineup"])}
    data = frames(g["seeds"][0], moves_from_record({"moves": g["moves"][0]}), g["size"])
    ranks = {}
    for e, r in zip(g["lineup"], g["results"][0]):
        ranks.setdefault(arm_of(e, RUN1), []).append(r["rank"])
    here = "; ".join(f"{NAME[a]} {num(st.mean(ranks[a]), 1)}" for a in ("A", "H1", "H2", "H3", "greedy"))
    return g, player(data, colours=cmap, per_tick=3, tick_ms=40,
                     caption=f"Semente {g['seeds'][0]}: {len(g['moves'][0])} turnos até todos estarem isolados. "
                             f"Lugar médio nesta partida (1 = primeiro): {here}. "
                             + " · ".join(key(c, NAME[n]) for c, n in (("k1", "A"), ("k2", "H1"), ("k3", "H2"), ("k4", "H3"), ("k5", "greedy"))))


def variant_clip(folder, size, caption):
    files = sorted(glob.glob(str(LIB / folder / "seed_*.npz")))
    if not files:
        return f"<p class='no'>(jogos de {folder} não encontrados em {LIB}; defina TRON_GAMES)</p>"
    return training_clip(files[0], size, caption)


def main():
    run1 = load_games(HERE / "results" / "run1")
    r1, n1, moves1, slow1, worst1 = paired(run1, RUN1, "A")
    run3 = load_games(HERE / "results" / "run3")
    r3 = paired(run3, RUN3, "N1R") if run3 else None
    splits, n_pos = split_table()
    g1, anim1 = run1_game(run1)

    body = f"""
<p class="lead">A geração 3 do ciclo de Expert Iteration (ver <code>agents/mcts/README.md</code>) precisa de uma receita:
que rede gera as partidas, quanta procura cada jogada recebe, em que tabuleiros se joga e se os rótulos do detetor de
erros entram no treino. Cada parte decide-se por uma <b>regra escrita antes do resultado</b>, sobre <b>partidas
emparelhadas</b> a 1 s por jogada, 17 riders, 128².</p>

<h2>1. Como se compara: partidas emparelhadas</h2>
<p>As redes candidatas jogam <b>na mesma partida</b>: 4 lugares cada (16) + 1 <code>greedy_space</code>, rodados pela
semente para que nenhuma rede fique sempre no mesmo canto. Em cada partida mede-se o lugar médio de cada rede nos
seus lugares; a comparação é a diferença por partida, com intervalo de confiança de 95% sobre as partidas. Como as
redes partilham o tabuleiro, a sorte da partida (posições iniciais, vizinhos) cancela-se na diferença.</p>
<ul>
<li><b>Regra:</b> uma alternativa só substitui a referência se o <b>limite inferior</b> do intervalo for &gt; 0.
Senão fica a referência, mesmo que a média seja favorável.</li>
<li><b>Condições:</b> 1 s por jogada, um núcleo por lugar, <code>--stop-sealed</code> (a partida acaba quando todos
estão isolados e o enchimento é resolvido pelo solver partilhado), todas as jogadas guardadas.</li>
</ul>
<p>Uma partida da execução 1, inteira: a de duração mediana entre as {n1}. Cada cor é uma rede (4 lugares
cada); a cabeça de cada rider é o quadrado mais escuro. A partida acaba quando todos os riders estão isolados
(<code>--stop-sealed</code>): daí em diante a ordem final depende só do espaço de cada um.</p>
{anim1}

<h2>2. Execução 1: como gastar 1 600 iterações (terminada)</h2>
<p>Pergunta: <b>a igual custo</b>, é melhor dar 800 iterações a todas as jogadas (A) ou concentrar a procura numa
parte delas? Cada braço gerou 40 partidas de treino com a <code>net1</code>; treinou-se uma rede por braço com as
mesmas definições; as quatro redes jogaram {n1} partidas emparelhadas.</p>
<ul>
<li><b>800 em todas as jogadas (A):</b> o esquema atual; todas as jogadas ensinam a política.</li>
<li><b>Caps: 40% completas (H1):</b> <i>playout caps</i> (KataGo): 40% das jogadas com procura completa (1 600 na
abertura, 800 depois); as outras 60% com 200 iterações, que só fazem avançar a partida e não ensinam a política.</li>
<li><b>Caps: mais na abertura (H2):</b> como H1, com 50% de procuras completas na abertura e 25% depois.</li>
<li><b>Caps: 4 árvores × 400 (H3):</b> como H1, mas cada procura completa são 4 árvores independentes de 400
iterações com os votos somados (o mesmo total de 1 600).</li>
</ul>
{rank_table(r1, "A")}
<p>{moves1:,} jogadas; {slow1} acima de 1 s (a mais lenta {num(worst1, 3)} s). As redes de cada partida jogam nas
mesmas condições, por isso a diferença é justa entre elas.</p>
<div class="box"><b>Conclusão.</b> Nenhuma alternativa tem limite inferior &gt; 0: fica "800 em todas as jogadas".
"Caps: 40% completas" é mensuravelmente pior. Explicação provável, não medida: as jogadas de 200 iterações (60%) não dão exemplos de
política, por isso a rede de H1 aprendeu de 40% das posições de A. <b>Esta execução só respondeu a "como dividir o mesmo custo"</b>; não testou gastar mais, que é a
pergunta da secção 5.</div>

<h3>Mais procura dá alvos melhores?</h3>
<p>Medido em {n_pos} posições da abertura de partidas reais da geração 2: cada procura joga 4 vezes (sementes
diferentes) e compara-se com o agente do torneio (8 árvores, 1 s, ~25 000 visitas na raiz somadas nas 8 árvores). Os dados e os scripts estão
em <code>experiments/2026-11-08-training-budget</code>.</p>
{splits}
<ul>
<li><b>A concordância com o agente do torneio sobe com a procura:</b> ~0,90 com 1 600 iterações, 0,915 com 3 200,
0,938 com 6 400 (4 × 1 600), 0,946 com 12 800.</li>
<li><b>Concordar consigo própria não chega:</b> 8 × 200 é a mais consistente (0,972) e a que menos concorda com o
torneio (0,871). Muitas árvores rasas erram sempre no mesmo sítio. A regra que escolheu a divisão de "Caps: 4 árvores" (4 × 400)
somava as duas colunas e por isso favoreceu divisões rasas.</li>
</ul>
"""
    if r3:
        rows3, n3, mv3, slow3, worst3 = r3
        body += f"""
<h2>3. Execução 3: rótulos do detetor de erros (a decorrer: {n3} de 48 partidas)</h2>
<p>O detetor de erros (<code>experiments/2026-11-08-mistake-finder</code>) encontra posições em que a nossa rede ficou
fechada mas havia uma fuga, e confirma-a repetindo a partida. Pergunta: treinar nesses rótulos melhora o jogo?</p>
<ul>
<li><b>net1 retreinada, sem rótulos (N1R):</b> os dados da <code>net1</code> (piloto + geração 1), treinados de novo:
o controlo, porque duas redes treinadas nos mesmos dados já diferem um pouco.</li>
<li><b>+ rótulos de fuga (N1L):</b> os mesmos dados + os rótulos de fuga (29 rótulos de partidas fora do conjunto de teste, ~880 posições
distintas, 1 rótulo por cada 4 posições normais).</li>
<li><b>net1, a rede submetida:</b> como referência.</li>
</ul>
{rank_table(rows3, "N1R")}
<p>Provisório: a decisão espera pelas 48 partidas e pela execução 4. No banco de erros, a N1L acerta a fuga em 24 de 24
tentativas nas posições em que treinou e em 3 de 12 nas posições guardadas para teste (N1R: 4 de 12): decorou as
posições em vez de aprender o padrão. (Os nomes curtos N1R, N1L, N1LT são os dos ficheiros das redes.) Só as partidas dizem se isso ajuda.</p>
"""
    body += """
<h2>4. Execução 4: que rede gera a geração 3 (em fila)</h2>
<p>As quatro candidatas na mesma partida, 4 lugares cada + 1 <code>greedy_space</code>, 24 partidas em cada PC:</p>
<ul><li><b>net1, a rede submetida;</b></li><li><b>net1 retreinada, sem rótulos (N1R);</b></li>
<li><b>+ rótulos de fuga (N1L);</b></li>
<li><b>+ rótulos de fuga e de fecho (N1LT):</b> N1L + 51 exemplos de quem fecha: em eventos em que a nossa rede jogou
bem e mesmo assim ficou fechada, a jogada do adversário que tapou a passagem.</li></ul>
<div class="box"><b>Regras (escritas antes de haver resultados):</b>
<ol>
<li><b>Rede geradora:</b> entre N1L e N1LT, a de maior média contra a <code>net1</code> entre as que têm limite
inferior &gt; 0; se nenhuma, a <code>net1</code>. Aplicada por <code>choose_generator.py</code>, que recusa decidir
com menos de 48 partidas.</li>
<li><b>Rótulos no ciclo:</b> entram no treino da geração 3 só se N1L ou N1LT baterem a N1R (mesmos dados sem rótulos)
com limite inferior &gt; 0 (execuções 3 e 4 juntas). O banco de erros passa a teste de promoção em qualquer caso.</li>
</ol></div>

<h2>5. O fatorial: mais procura ou mais partidas, e que tabuleiros (em fila)</h2>
<p>Duas perguntas no mesmo conjunto de partidas, com a rede escolhida na execução 4 a gerar tudo. Cada braço custa
o mesmo cálculo (~144 partidas de A, ~630 milhões de iterações):</p>
<div class='scroll'><table><tr><th></th><th>só 128² vazio</th><th>75% 128² vazio + 25% variantes</th></tr>
<tr><td><b>Mais partidas (A-more):</b> 800 em todas as jogadas, ~144 partidas</td><td>rede 1</td><td>rede 2</td></tr>
<tr><td><b>Mais procura (HQ):</b> 40% das jogadas com 4 árvores × 1 600, as outras com 800 (todas ensinam), 40 partidas</td><td>rede 3</td><td>rede 4</td></tr>
</table></div>
<ul>
<li><b>Orçamento:</b> (3 + 4) contra (1 + 2). "Mais procura" dá alvos melhores em 40% das posições; "Mais partidas"
dá 3,6 vezes mais partidas pelo mesmo custo. É a pergunta "qualidade ou quantidade".</li>
<li><b>Tabuleiros:</b> (2 + 4) contra (1 + 3). O objetivo é que a rede aprenda a competir em espaço apertado: a
fechar passagens e a não ser fechada. Os 25% dividem-se pelo que cada tabuleiro mediu (situações apertadas pelo mesmo
cálculo): <b>64² 40%</b> (a fonte mais forte), <b>construtores, quase fechado 20%</b> (corredores e estrangulamentos:
passagens para fechar), <b>rastos reais 20%</b>, <b>96² 20%</b>. Ficam de fora os construtores "aberto" (quase igual
ao tabuleiro vazio) e "fechado" (em 5 de 12 partidas medidas não chega a separar ninguém). Só obstáculos com forma de
rasto.</li>
<li><b>Juízo:</b> uma execução emparelhada com as quatro redes, só no 128² vazio, 17 riders, 1 s. A regra é a mesma:
limite inferior &gt; 0.</li>
</ul>
<h3>Como são as variantes</h3>
<p>Os tabuleiros mais densos e os obstáculos servem para produzir mais situações apertadas (fechos, armadilhas) por
cálculo. Medido em <code>experiments/2026-11-08-board-variants</code>, pelo mesmo número de iterações: o 64² dá 3,3
vezes os colapsos e 9,7 vezes as armadilhas do 128² vazio; o 96² e os rastos reais cerca de 2 vezes; os construtores
1,1–1,5 vezes. Partidas dessa medição (<code>net2</code>, 800 iterações):</p>
"""
    body += variant_clip("variants/size64", 64, "<b>64² (40% das variantes):</b> os mesmos 17 riders com um quarto do espaço.")
    body += variant_clip("obstacles/size128_built_almost", 128,
                         "<b>Construtores, quase fechado (20%):</b> antes da partida, riders baratos desenham rastos que ficam como "
                         "paredes: corredores e estrangulamentos, sem fechar ninguém. Passagens para fechar e para não deixar fechar.")
    body += variant_clip("obstacles/size128_trails", 128,
                         "<b>Rastos reais (20%):</b> os rastos de uma partida da geração 2 num turno a 15–50% da sua duração, deslocados e "
                         "rodados: as partidas começam já no meio-jogo. Nas 12 partidas medidas ficam ocupados 15–44% do tabuleiro (média 27%); "
                         "em 9 os 17 riders começam na mesma região, em 3 em 2–3 regiões, nunca um rider sozinho.")
    body += variant_clip("variants/size96", 96, "<b>96² (20%):</b> cerca de metade do espaço por rider.")
    body += """
<h2>6. Reproduzir</h2>
<ul>
<li><code>paired.sh</code>: as partidas emparelhadas (variáveis <code>NETS</code>, <code>REPS</code>, <code>FIRST</code>,
<code>COUNT</code>, <code>PAR</code>); <code>paired_report.py</code>: a tabela de diferenças.</li>
<li><code>jobs/</code>: os scripts exatamente como correram em cada PC (prefixo <code>laptop-</code> /
<code>desktop-</code>; caminhos das máquinas). As partidas de treino e as redes ficam fora do repositório.</li>
<li><code>results/run1</code>, <code>results/run3</code>: cada partida emparelhada, com as jogadas e os tempos.
<code>results/score_nets.txt</code>: concordância de cada rede nas posições de abertura (o script que a calculou
perdeu-se numa pasta temporária; o resultado ficou).</li>
<li><code>python report.py</code> regenera esta página (os clipes das variantes precisam das partidas de treino:
<code>TRON_GAMES=pasta</code>).</li>
</ul>
"""
    meta = f"Experiência da geração 3 · {len(run1)} partidas da execução 1 · gerado por <code>report.py</code>"
    (HERE / "report.html").write_text(page("Receita da geração 3", meta, body))
    print(f"report.html: {(HERE / 'report.html').stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
