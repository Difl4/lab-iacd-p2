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

**Resultados (127 jogos, fechada a 23 nov.).** 58 jogos do primeiro computador (sementes a partir de 5 700 000) e 69
do segundo (a partir de 5 800 000). A experiência fechou-se sem chegar aos jogos previstos: a pergunta já tinha
resposta e as versões seguintes (`../2026-11-17-mm-all-versions`) repetem a comparação com mais jogos. Lugar médio,
1 = ganhou, 8 = último:

| agente | lugar médio (IC 95%) | vitórias | turnos sobrevividos |
|---|---|---|---|
| `mm_brs` | 3,81 [3,48; 4,15] | 15,7% | 1514 |
| MCTS (por lugar) | 3,93 [3,66; 4,20] | 20,9% | 1486 |
| `mm_table` | 4,19 [3,83; 4,54] | 15,0% | 1450 |
| `mm_paranoid_all` | 4,22 [3,86; 4,57] | 16,5% | 1425 |
| `mm_ordering` | 4,37 [3,95; 4,77] | 22,0% | 1429 |
| `mm_brs_table` | 4,39 [4,01; 4,74] | 16,5% | 1406 |
| `greedy_space` | 7,17 [6,94; 7,39] | 0,0% | 680 |

Emparelhado por jogo (> 0: o primeiro à frente):

- **A tabela não melhora o `mm_ordering`.** `mm_table` contra `mm_ordering`: +0,19 [−0,39; +0,80] (66 à frente,
  56 atrás); contra o `mm_paranoid_all` +0,04 [−0,50; +0,58]. Mover os riders fora da equipa pela tabela não muda o
  lugar, ao contrário do MCTS (+1,13). Hipótese, não medida: no minimax esses riders só contam nas folhas, ao fim de
  3–4 rondas, e quase nunca chegam a mudar o território da equipa.
- **O `mm_brs_table` fica atrás do `mm_brs`**: −0,57 [−1,11; −0,03] (53 à frente, 70 atrás), apesar de procurar
  1,6 rondas mais fundo. Hipótese, não medida: o corte das respostas improváveis deixa de ver as viragens raras que
  nos fecham. O teste seria o BRS+ pela tabela sem o corte (`CUT = 0`).
- **Contra o MCTS** (800 iterações fixas, não o agente do torneio a 1 s) os minimax a 0,25 s não se distinguem:
  `mm_table` −0,04 [−0,60; +0,55] e −0,48 [−1,02; +0,07] contra os dois lugares MCTS.
- Nenhuma jogada passou de 1 s (máximo 586 ms, num MCTS), 0 incidentes.
