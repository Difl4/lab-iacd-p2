# A tabela dos adversários no minimax

**Pergunta.** A tabela P(seguir em frente) melhorou a procura do MCTS em +1,13 lugares
(`../2026-11-12-opponent-model`). Melhora também os minimax?

- `mm_table`: o `mm_ordering`, com os riders fora da equipa a mover-se pela tabela em vez de ficarem parados.
- `mm_brs_table`: o `mm_brs`, com BRS+ pela tabela e as respostas improváveis (< 5%) cortadas.

Os dois têm também o tempo adaptável (1 s − 50 ms − 2× o maior atraso, em vez de 0,75 s).

## 1. Profundidade (`depth.py`)

30 posições de partidas 128² com 8 riders `greedy_space` (de 15 em 15 turnos, enquanto vivem ≥ 4 e o rider 0 não
está isolado). Cada agente procura com o seu tempo; conta a última profundidade completa.

| agente | tempo | profundidade média | mediana | mín–máx |
|---|---|---|---|---|
| `mm_ordering` | 0,75 s | 3,47 | 3 | 3–4 |
| `mm_table` | 0,95 s | 3,57 | 4 | 3–4 |
| `mm_brs` | 0,75 s | 2,00 | 2 | 2–2 |
| `mm_brs_table` | 0,95 s | 3,60 | 4 | 3–5 |

- No `mm_table` o tempo a mais quase só paga o custo de mover os outros riders.
- No `mm_brs_table` o ganho é grande (+1,6 rondas), e vem sobretudo do corte: à mesma profundidade avalia menos de
  metade das posições.
- Nenhuma jogada passou de 1 s numa segunda medição (máximo 0,95 s). Numa primeira houve uma de 1,016 s no
  `mm_table`, que não se repetiu.

## 2. Partidas (`run.py`, `game.py`)

128², 8 riders por partida: `mm_ordering`, `mm_table`, `mm_brs`, `mm_brs_table`, `mm_paranoid_all`, 2 × MCTS (o do
`main`: `net1` + tabela, 800 iterações fixas) e `greedy_space`. **Todos os minimax a 0,25 s por jogada**, para caber
numa manhã e para que só o modelo dos adversários mude (o tempo adaptável fica medido só na secção 1).

    nohup caffeinate -i python experiments/2026-11-17-mm-opponent-table/run.py > /dev/null 2>&1 &
    python experiments/2026-11-17-mm-opponent-table/report.py

Retoma onde parou; `touch results/STOP` deixa acabar os jogos a meio e não começa mais nenhum.

**Resultados (69 de 200 partidas; a corrida foi parada com `results/STOP`):** `report.py`, lugar médio em 8 riders
com intervalo de 95% (reamostrando partidas). O MCTS ocupa dois lugares em cada partida.

| agente | lugar médio | IC 95% | vitórias | turnos sobrevividos |
|---|---|---|---|---|
| `mm_brs` | 3,60 | [3,18; 4,03] | 13,0% | 1 554 |
| MCTS (`net1` + tabela, 800 iterações) | 3,78 | [3,41; 4,15] | 21,0% | 1 495 |
| `mm_table` | 4,27 | [3,80; 4,74] | 11,6% | 1 424 |
| `mm_brs_table` | 4,36 | [3,86; 4,84] | 17,4% | 1 399 |
| `mm_paranoid_all` | 4,46 | [4,01; 4,93] | 11,6% | 1 375 |
| `mm_ordering` | 4,55 | [4,01; 5,07] | 17,4% | 1 387 |
| `greedy_space` | 7,21 | [6,92; 7,48] | 0,0% | 648 |

Cada variante com a tabela contra o agente de onde vem, nas mesmas partidas (> 0 = a variante acabou à frente):

| | diferença | IC 95% | à frente / atrás / empate |
|---|---|---|---|
| `mm_table` contra `mm_ordering` | +0,28 | [−0,51; +1,08] | 37 / 29 / 3 |
| `mm_brs_table` contra `mm_brs` | **−0,75** | **[−1,41; −0,07]** | 26 / 40 / 3 |

- **A 0,25 s, a tabela não melhora os minimax.** O `mm_table` não se distingue do `mm_ordering`, e o `mm_brs_table`
  fica atrás do `mm_brs`, apesar de chegar 1,6 rondas mais fundo (secção 1).
- O `mm_brs` sem tabela é o melhor minimax e fica ao nível do MCTS a 800 iterações fixas. No torneio o MCTS procura
  ~1 s em 8 árvores, muito mais do que aqui; esta arena não compara os dois ao tempo do torneio.
- 0 incidentes; jogada mais lenta 0,38 s (`mm_ordering`).
