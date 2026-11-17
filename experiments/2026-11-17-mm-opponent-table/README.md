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

**Resultados:** por preencher.
