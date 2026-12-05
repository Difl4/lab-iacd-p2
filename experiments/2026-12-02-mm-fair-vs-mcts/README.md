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
`2026-11-25-mm-vs-mcts-16/results/`. O `report.py` desta pasta lê só os `seed_*.json`, por isso não o inclui.
