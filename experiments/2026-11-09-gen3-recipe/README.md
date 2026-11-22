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
- **Execução 2 (30 partidas, só a parte do portátil; a do desktop ficou por correr):** contra "800 em todas as
  jogadas" (A): "+ 25% tabuleiros alternativos" (AMIX) +0,07 [−1,19; +1,33], "riders fracos variáveis" (W)
  −0,65 [−2,20; +0,90], `net1` +0,36 [−0,76; +1,48]. Nada se distingue.
- **Execução 3 (terminada, 48 partidas):** "+ rótulos de fuga" (N1L) contra a mesma rede sem rótulos (N1R):
  −0,24 [−1,08; +0,59].
- **Execução 4 (terminada, 48 partidas: `net1`, N1R, N1L, N1LT × 4 + 1 `greedy_space`):**

  | contra | N1R | N1L | N1LT |
  |---|---|---|---|
  | `net1` | −0,36 [−1,29; +0,56] | +0,61 [−0,39; +1,61] | +0,10 [−0,89; +1,09] |
  | N1R | — | +0,97 [+0,01; +1,93] | +0,46 [−0,50; +1,42] |

  23 jogadas acima de 1 s em 401 644.
- **Decisões, pelas regras fixadas antes:**
  - **Rede geradora: fica a `net1`** (nenhuma candidata com limite inferior > 0 contra ela).
  - **Rótulos: não entram.** A regra junta as execuções 3 e 4: N1L contra N1R +0,36 [−0,27; +1,00] (96 partidas).
    Só na execução 4 o limite inferior é > 0.
  - **N1L contra a `net1`**, juntando as duas execuções (uma comparação que nenhuma regra fixou antes): +0,54
    [−0,10; +1,18], 96 partidas. Talvez um pouco melhor, por confirmar numa execução própria.

## Mudança de plano (2026-11-09)

O torneio interno mostrou a rede 1 muito à frente da procura sem rede e as redes 2 e 3 sem diferença dela. A
explicação mais provável (não medida) é que o valor das folhas da procura nunca aprende. Antes de fixar a receita:

- **Os braços de "mais procura" saíram do fatorial:** o número de iterações não se decide aqui.
- **Os tabuleiros alternativos ficam em espera**, para serem medidos com a procura que ficar.
- **O valor aprendido nas folhas** testa-se em [`../2026-11-10-leaf-value`](../2026-11-10-leaf-value): prevê
  melhor, mas não joga melhor com a `net1`; a seguir, uma rede treinada em partidas jogadas com ele.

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

Sementes: execução 1 9600000+, execução 2 9800000+, execução 3 9700000+, execução 4 9900000+ (9900000–23 e
9900100–23). O fatorial:
"Mais procura" = `--caps 0.4 800 6400 6400 --caps-trees 4`; as variantes com `--size 64|96`,
`--obstacles built:almost` e `--obstacles trails --obstacle-games PASTA`.
- `python report.py` regenera o relatório.

## Mais árvores ou uma mais funda? (revisto a 21 Nov, `depth_vs_parallel.py`)

`choose_split.py` comparou cada divisão (árvores × iterações) com a maioria das suas próprias corridas, o que favorece
muitas árvores rasas (concordam entre si). Contra uma referência forte (uma árvore de 50 000 iterações guiada pela rede,
nas 265 posições em que as suas duas corridas concordam; `results/depth_vs_parallel.txt`) a ordem inverte-se: com as
mesmas iterações, uma árvore escolhe melhor que muitas (1×1600 .939, 2×800 .905, 4×400 .890, 8×200 .858;
1×1600 − 8×200 = +0,081 [+0,050; +0,114]); 8×1600 fica igual a 1×1600 (−0,003). Daí a árvore partilhada pelos 8
núcleos (`../2026-11-20-root-prior`).
