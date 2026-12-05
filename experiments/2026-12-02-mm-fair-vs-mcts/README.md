# O mm_brs_fair contra o agente submetido

**Pergunta.** Como se sai o `mm_brs_fair` num torneio só contra o agente submetido (`submission/`, o `mcts.sharp`)?

**Método.** 16 riders em 128², 8 de cada, lugares alternados (trocados nas sementes ímpares), 1,5 s por jogada (o
limite do torneio desde 24 nov.); o `mm_brs_fair` procura 1,25 s num núcleo, o MCTS usa os 8. Um jogo de cada vez
(lançado com `--battery`, sem esperar pela corrente), sementes a partir de 6 500 000, código copiado para `~/.cache/lab-iacd-p2/mm-fair-vs-mcts`.

    nohup caffeinate -is python experiments/2026-12-02-mm-fair-vs-mcts/run.py --games 4 > /dev/null 2>&1 &
    python experiments/2026-12-02-mm-fair-vs-mcts/report.py      # resultados até agora
    touch experiments/2026-12-02-mm-fair-vs-mcts/results/STOP    # não começa mais jogos

## Resultados

4 jogos, sem incidentes:

| agente | rank médio (de 16) | vitórias | sobreviveu (mediana) | jogada mais lenta |
|---|---|---|---|---|
| submetido | 7,16 | 2 | 914 | 1,47 s |
| `mm_brs_fair` | 9,84 | 2 | 735 | 1,26 s |

Diferença −2,69 [−3,88; −1,31]: o `mm_brs_fair` ficou atrás nos 4 jogos. São poucos jogos para confiar na largura do
intervalo, e sem o `mm_brs_fast` na mesa isto não diz se o bónus da parte justa ajuda. Parte dos jogos correu à
bateria, que pode ter abrandado as procuras.

## Com o `mm_brs_fast` na mesa

`results/eval_seed0.json` (Beatriz, 4 dez., commit `191125f`): 10 jogos de `tron.evaluate` em 128², 16 riders, com
8 cópias do MCTS (`agents.mcts.play`), 4 do `mm_brs_fair` e 4 do `mm_brs_fast`, sementes 0 a 9. Estava por engano em
`2026-11-25-mm-vs-mcts-16/results/`. O `report.py` desta pasta lê só os `seed_*.json`, por isso não o inclui. Os
números abaixo vêm do `load_report` de `tron.evaluate`.

Os riders fechados numa região são acabados por um solver comum (`stop_sealed`), por isso o lugar mede o jogo aberto.
O MCTS jogou até ~1,5 s (mediana 1,24 s, máximo 1,49 s) e os dois minimax com o orçamento por omissão de 0,75 s
(máximo 0,89 s): têm metade do tempo da primeira corrida. Nenhum jogo teve incidentes nem chegou ao limite (1 062 a
1 664 turnos). No commit `191125f` o `mm_brs_fast` já tem `MAX_RIDERS = 17`, que o `mm_brs_fair` também usa.

| agente | lugar médio (de 16) | IC 95% | vitórias (de 10) | sobreviveu (média) |
|---|---|---|---|---|
| MCTS (8 lugares) | 8,09 | [7,10; 9,13] | 6 | 851 |
| `mm_brs_fast` (4) | 8,72 | [7,22; 10,25] | 3 | 820 |
| `mm_brs_fair` (4) | 9,09 | [7,74; 10,41] | 1 | 787 |

Emparelhado, no mesmo jogo, com a média dos lugares de cada agente (positivo = a primeira linha à frente):

| | diferença | IC 95% | à frente / atrás / empate |
|---|---|---|---|
| `mm_brs_fair` contra o MCTS | −0,99 | [−2,36; +0,28] | 3 / 6 / 1 |
| `mm_brs_fast` contra o MCTS | −0,63 | [−2,45; +0,98] | 6 / 4 / 0 |
| `mm_brs_fair` contra o `mm_brs_fast` | −0,36 | [−2,49; +1,80] | 5 / 5 / 0 |

Nenhum intervalo exclui o 0. Com o `mm_brs_fast` na mesa, o bónus da parte justa não se vê: o `mm_brs_fair` fica à
frente do `mm_brs_fast` em 5 jogos e atrás em 5. Os dois minimax ficam perto do MCTS, e mais perto do que na primeira
corrida (−2,69). Mas as duas corridas não são comparáveis diretamente: aqui os 8 lugares dos minimax dividem-se por dois agentes (em vez
de 8 `mm_brs_fair`), e cada minimax procura 0,75 s em vez de 1,25 s.
