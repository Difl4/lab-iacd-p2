# Receita da geração 3

Explicação completa, com partidas animadas: [`report.html`](report.html) (abrir no browser a partir do clone; o
GitLab mostra o HTML como código).

**Pergunta.** Com que receita gerar as partidas de treino da geração 3 do ciclo de Expert Iteration
(`agents/mcts/README.md`): que rede gera, quanta procura por jogada, que tabuleiros, e se os rótulos do detetor de
erros entram no treino?

**Método.** Uma rede por alternativa, treinada com as mesmas definições (janela 15, MLP 256-128, 5 épocas, política
só de procuras com 800+ iterações). As redes jogam **na mesma partida** (17 riders, 128², 1 s por jogada, um núcleo
por lugar, `--stop-sealed`, jogadas guardadas), e compara-se o lugar médio por partida. Uma alternativa só substitui a
referência se o **limite inferior** do intervalo de 95% da diferença for > 0. As regras foram escritas antes dos
resultados.

## Resultados

- **Execução 1 (terminada, 68 partidas):** a igual custo, "800 em todas as jogadas" (A) fica. "Caps: 40% completas"
  (H1) é pior: −0,81 [−1,61; −0,01] lugares; "Caps: mais na abertura" (H2) −0,35 [−1,09; +0,39]; "Caps: 4 árvores
  × 400" (H3) +0,46 [−0,32; +1,25]. Só testou dividir o mesmo custo, não gastar mais.
- **Mais procura dá alvos melhores** (300 posições da abertura, `experiments/2026-11-08-training-budget`): a
  concordância com o agente do torneio sobe de ~0,90 (1 600 iterações) para 0,938 (4 × 1 600) e 0,946 (8 × 1 600).
- **Execução 3 (a decorrer):** "+ rótulos de fuga" (N1L) contra a mesma rede sem rótulos (N1R); provisório no
  relatório.

## Em fila (correm sozinhas, por esta ordem)

1. **Execução 4:** `net1`, N1R, N1L e N1LT (+ exemplos de fecho) na mesma partida, 48 partidas. Decide a rede
   geradora (`choose_generator.py`: a de maior média contra a `net1` com limite inferior > 0, senão a `net1`) e se
   os rótulos entram no ciclo (N1L ou N1LT contra N1R, limite inferior > 0).
2. **Fatorial**, gerado pela rede escolhida: "Mais partidas" (800 em todas, ~144 partidas) contra "Mais procura"
   (40% das jogadas com 4 árvores × 1 600, as outras com 800), cada um com e sem 25% de tabuleiros alternativos
   (pelo que cada um mediu de situações apertadas: 64² 40%, construtores quase fechado 20%, rastos reais 20%,
   96² 20%). Quatro redes, a mesma regra.

## Ficheiros

- `paired.sh`, `paired_report.py`: as partidas emparelhadas e a tabela de diferenças.
- `choose_generator.py`, `choose_split.py`: as regras de decisão. `arm_w.py`: o braço com riders fracos.
- As partidas: no arquivo `data/games` (origens `gen3-recipe/arm_*` para as partidas de treino dos braços,
  `gen3-recipe/run*` para as emparelhadas); `results/run*_times.json`: os tempos por jogada de cada lugar.
  As redes: `data/nets/`.
- `results/score_nets.txt`: a concordância de cada rede nas posições da abertura (o script que a calculou perdeu-se
  numa pasta temporária).

## Como correu

Partidas de treino dos braços (40 por braço, `net1`, 17 riders, 128², 8 riders fracos):

```bash
python -m agents.mcts.train.generate --seeds S S+40 --out exp/BRAÇO --net agents/mcts/weights/net1.npz \
  --iterations 800 --budgets 25 400 --weak 8 --opponents 7 [opções do braço]
```

| braço | sementes | opções |
|---|---|---|
| A | 9500000+ | — |
| H1 | 9510000+ | `--caps 0.4 200 1600 800` |
| H2 | 9520000+ | `--caps 0.5 200 1600 800 --caps-later-share 0.25` |
| H3 | 9530000+ | `--caps 0.4 200 1600 800 --caps-trees 4` |
| W | 9540000+ | `python arm_w.py 9540000 9540040 exp/W net1.npz` (0–8 riders fracos por partida, 5–100 iterações) |

Uma rede por braço, sempre com as mesmas definições:

```bash
python -m agents.mcts.train.train --data PASTA --crop 15 --hidden 256 128 --epochs 5 --policy-min-iterations 800 --save REDE.npz
```

N1R: os dados da `net1` (piloto + geração 1); N1L: os mesmos + os rótulos de `labels_build.py`; N1LT: N1L + os
exemplos de `trap_build.py` (os dois em `experiments/2026-11-08-mistake-finder`).

Partidas emparelhadas (4 redes × 4 lugares + 1 `greedy_space`, ou 3 × 5 + 2):

```bash
CODE=. PY=python NETS="a.npz|b.npz|c.npz|d.npz" REPS=4 OUT=pasta FIRST=SEMENTE COUNT=40 PAR=16 bash paired.sh
```

Sementes: execução 1 9600000+, execução 2 9800000+, execução 3 9700000+, execução 4 9900000+. O fatorial:
"Mais procura" = `--caps 0.4 800 6400 6400 --caps-trees 4`; as variantes com `--size 64|96`,
`--obstacles built:almost` e `--obstacles trails --obstacle-games PASTA`.
- `python report.py` regenera o relatório.
