"""Writes report.html: can a net forecast who will own which cells, better than today's territory count?

    python report.py        # reads results/gate_scores.txt, the nets in data/nets/forecast, games from data/games

The map comparison runs the r128 "count" net on held-out games (seed % 10 == 0, never trained on) at turn TURN.
"""

import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "2026-11-08-board-variants"), str(REPO)]
import p1data  # noqa: E402
import p1train  # noqa: E402
from experiments.gameview import archive_frames, archive_game, key, page, player, rider_colours  # noqa: E402

TURN = 40
TEST_SEEDS = (1000000, 1000010, 1000020)
RUNS = (("r32", "32², janela do tabuleiro em blocos de 4×4"), ("r128_totals", "128², com o total de cada rider como entrada"),
        ("r128_count", "128², com uma perda no total de cada rider"))


def num(x, d=3, sign=False):
    return (f"{x:+.{d}f}" if sign else f"{x:.{d}f}").replace(".", ",").replace("-", "−")


def gate():
    """Per run, from results/gate_scores.txt: cost, the opening gain over Voronoi (best predictor) and the
    collapse AUCs, on the loop's held-out games."""
    text = (HERE / "results" / "gate_scores.txt").read_text()
    out = []
    for (name, what), part in zip(RUNS, text.split("## res ")[1:]):
        loop = part.split("open: pair-order")[0]
        ms = float(re.search(r"([\d.]+) ms per position", part).group(1))
        gains = [(m.group(1), float(m.group(2)), float(m.group(3)), float(m.group(4)))
                 for m in re.finditer(r"15-17, (\w+ \w+) - voronoi: ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", loop)]
        best = max(gains, key=lambda g: g[1])
        auc = {k: tuple(float(x) for x in m.groups()) for k, m in
               ((k, re.search(rf"collapse within {k}: .*?AUC forecast ([\d.]+), cells now ([\d.]+), trend ([\d.]+)", loop)) for k in (10, 30))}
        out.append(dict(name=name, what=what, ms=ms, best=best, auc=auc))
    return out


def forecast(seed, turn, model):
    """For each living rider: the cells it really fills after `turn`, its Voronoi cells then, and the forecast's
    most probable cells for it (as many as the forecast's expected count)."""
    g = archive_game("loop/gen_001", seed)
    d = p1data.build(seed, g["moves"].astype(np.int32))
    al = d["alive"][turn]
    s = dict(owner=d["vor"][turn // 10], trail=np.where((d["laid"] >= 0) & (d["laid"] <= turn), d["who"], -1).astype(np.int8),
             heads=d["heads"][turn].astype(np.int64), heading=d["heading"][turn].astype(np.int64), alive=al,
             target=np.zeros((len(p1train.HORIZONS), 128, 128), np.int8))
    x, xn, base, _, alive = p1train.batch_tensors([s], 128)
    with torch.no_grad():
        prob = F.softmax(model(x, xn, base, alive), 1)[0, :, -1].numpy()      # horizon "end"
    free = d["laid"] > turn
    rows = []
    for i in np.flatnonzero(al):
        truth = free & (d["who"] == i)
        vor = free & (s["owner"] == i)
        k = int(round(prob[i].sum()))
        fc = np.zeros(128 * 128, bool)
        fc[np.argsort(-prob[i].ravel())[:k]] = True
        fc = fc.reshape(128, 128) & free
        iou = lambda a, b: (a & b).sum() / max(1, (a | b).sum())  # noqa: E731
        rows.append(dict(rider=int(i), truth=truth, vor=vor, fc=fc, n_truth=int(truth.sum()), n_vor=int(vor.sum()),
                         n_fc=k, iou_fc=iou(fc, truth), iou_vor=iou(vor, truth)))
    return g, rows


def main():
    runs = gate()
    model = p1train.Forecast(128)
    model.load_state_dict(torch.load(REPO / "data" / "nets" / "forecast" / "r128_count.pt", map_location="cpu"))
    model.eval()
    games = {seed: forecast(seed, TURN, model) for seed in TEST_SEEDS}

    table = ["<div class='scroll'><table><tr><th>rede</th><th>custo por posição (1 núcleo)</th>"
             "<th>abertura: ordenar os riders, ganho sobre Voronoi</th><th>colapso em 30 turnos (AUC): previsão / território agora</th></tr>"]
    for r in runs:
        name, gain, lo, hi = r["best"]
        a30 = r["auc"][30]
        table.append(f"<tr><td><b>{r['name']}</b>: {r['what']}</td><td>{num(r['ms'] / 1000, 2)} s</td>"
                     f"<td>{num(gain, sign=True)} [{num(lo, sign=True)}; {num(hi, sign=True)}] ({name})</td>"
                     f"<td>{num(a30[0])} / {num(a30[1])}</td></tr>")
    table = "".join(table) + "</table></div>"

    maps = ["<div class='scroll'><table><tr><th>partida de teste</th><th>sobreposição com o real: previsão</th>"
            "<th>território de Voronoi</th><th>riders em que a previsão é melhor</th><th>células previstas (mín.–máx.)</th>"
            "<th>células reais (mín.–máx.)</th></tr>"]
    for seed, (_, rows) in games.items():
        maps.append(f"<tr><td>{seed}</td><td>{num(np.mean([r['iou_fc'] for r in rows]))}</td><td>{num(np.mean([r['iou_vor'] for r in rows]))}</td>"
                    f"<td>{sum(r['iou_fc'] > r['iou_vor'] for r in rows)} de {len(rows)}</td>"
                    f"<td>{min(r['n_fc'] for r in rows)}–{max(r['n_fc'] for r in rows)}</td>"
                    f"<td>{min(r['n_truth'] for r in rows)}–{max(r['n_truth'] for r in rows)}</td></tr>")
    maps = "".join(maps) + "</table></div>"

    seed = TEST_SEEDS[0]
    g, rows = games[seed]
    gains = sorted(rows, key=lambda r: r["iou_fc"] - r["iou_vor"])
    ex = gains[len(gains) // 2]                                     # the median rider, not the best
    me = ex["rider"]
    cells = lambda m: [int(x) for x in np.flatnonzero(m.ravel())]  # noqa: E731
    events = [
        {"turn": TURN, "short": "território agora", "area": cells(ex["vor"]), "span": 1,
         "label": f"hoje: as {ex['n_vor']} células livres mais perto do rider {me} do que de qualquer outro (Voronoi)"},
        {"turn": TURN + 1, "short": "a previsão", "area": cells(ex["fc"]), "span": 1,
         "label": f"a previsão: as {ex['n_fc']} células mais prováveis de serem ocupadas pelo rider {me} até ao fim"},
        {"turn": g["turns"], "short": "o real", "area": cells(ex["truth"]), "span": 5,
         "label": f"o real: as {ex['n_truth']} células que o rider {me} ocupou depois do turno {TURN}"},
    ]
    anim = player(archive_frames(g), colours=rider_colours(g["budgets"], {me: "us"}), events=events,
                  per_tick=max(1, g["turns"] // 300), tick_ms=40,
                  caption=f"Partida de teste {seed} (geração 1, nunca usada no treino), {key('us', f'o rider {me}')} e os outros "
                          f"cada um na sua cor. No turno {TURN}: sobreposição com o real {num(ex['iou_fc'], 2)} (previsão) contra "
                          f"{num(ex['iou_vor'], 2)} (Voronoi); é o rider mediano dos {len(rows)}, não o melhor exemplo.")

    body = f"""
<p class="lead">A procura avalia cada folha pelo território de agora (células de Voronoi: as que cada rider alcança
primeiro). Na abertura isso diz pouco sobre o fim. Pergunta: uma rede consegue prever quem vai ficar com que parte do
tabuleiro, e com isso ordenar melhor os riders do que o território de agora?</p>

<h2>1. O que se treinou</h2>
<ul>
<li><b>Dados</b> (<code>p1data.py</code>): 300 partidas do ciclo e 64 do torneio interno; uma posição a cada 20
turnos. Divisão por semente: <code>semente % 10 == 0</code> teste, <code>== 1</code> validação, o resto treino.</li>
<li><b>Alvo:</b> para cada bloco do tabuleiro, a parte de cada rider (ou de ninguém) daqui a 10, 30, 100 e 300
turnos e no fim (as células que cada um ainda vai ocupar).</li>
<li><b>Rede</b> (<code>p1train.py</code>): uma rede convolucional partilhada por todos os riders, no referencial do
tabuleiro, com as bordas do toro. Começa exatamente no território de agora (corrige-o), por isso nunca parte de
pior.</li>
<li><b>Três resoluções do mapa</b> foram planeadas (32², 64², 128²). Correram 32² e duas variantes de 128². Duas
corridas de ensaio, de 64² e 128², usaram só uma amostra pequena (1 partida de teste) e não contam.</li>
</ul>

<h2>2. Resultados (30 partidas de teste do ciclo)</h2>
{table}
<ul>
<li><b>Ordenar os riders na abertura</b> (15–17 vivos): em cada par de riders com lugares finais diferentes, a
previsão acerta a ordem um pouco mais vezes do que o território de agora: +0,01 a +0,02. Nas 6 partidas de teste do
torneio interno as diferenças ficam quase todas dentro do ruído (<code>results/gate_scores.txt</code>).</li>
<li><b>Prever colapsos</b> (metade do espaço perdida em 30 turnos): a variante "perda no total" é um pouco melhor do
que o território de agora; a 10 turnos, empate.</li>
<li><b>Custo:</b> 1,7–2,1 s por posição a 128² (30 ms a 32²), contra ~0,2 ms por folha da procura hoje. Assim não
cabe na procura.</li>
</ul>

<h2>3. O mapa em si não é melhor</h2>
<p>O ganho acima é na <i>quantidade</i> de células de cada rider. <i>Onde</i> elas ficam: no turno {TURN} de 3
partidas de teste, para cada rider, as células mais prováveis segundo a previsão (tantas quantas a previsão espera)
contra o território de agora, comparadas com as que o rider ocupou de facto (sobreposição = interseção ÷ união):</p>
{maps}
<ul>
<li><b>No mapa, a previsão fica ao nível do território de agora</b>: um pouco acima numa partida, abaixo nas outras
duas. E os dois sobrepõem-se pouco com o real: no turno 40 ainda falta quase todo o jogo.</li>
<li><b>Comprime as quantidades:</b> prevê para todos um número parecido de células, enquanto o real varia muito. É
por isso que o ganho em ordenar os riders é pequeno.</li>
</ul>

<h2>4. Um exemplo</h2>
<p>Os três momentos marcados mostram, para o mesmo rider, o território de agora, a previsão e o que aconteceu.</p>
{anim}

<h2>5. Conclusão</h2>
<div class="box">Um ganho pequeno e real em ordenar os riders na abertura, nenhum ganho claro no mapa, e um custo que não
cabe na procura. Fica em pausa: só vale a pena com mais dados (as partidas das próximas gerações) ou se for usado
uma vez por jogada, na raiz, em vez de em cada folha.</div>

<h2>6. Reproduzir</h2>
<ul>
<li><code>p1data.py</code> (dados; usa a contagem de Voronoi de
<code>experiments/2026-11-08-board-variants/leafbench.py</code>), <code>p1train.py</code> (treino; as três corridas
válidas: <code>--res 32</code>, <code>--res 128 --totals</code>, <code>--res 128 --count-loss 0.5</code>),
<code>p1score.py</code> (a tabela da secção 2). <code>early.py</code>, <code>early_score.py</code>: as variáveis
da abertura usadas como referência.</li>
<li>As redes: <code>data/nets/forecast/</code>. As previsões nas posições de teste:
<code>results/*.eval.json.gz</code>.</li>
</ul>
"""
    (HERE / "report.html").write_text(page("Prever o território", "3 corridas válidas · gerado por <code>report.py</code>", body))
    print(f"report.html: {(HERE / 'report.html').stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
