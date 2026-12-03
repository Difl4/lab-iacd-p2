# Manter a fronteira até à parte justa

**Pergunta.** O bónus do `mm_brs_fair` (fronteira × o que falta para a parte justa) joga melhor do que o `mm_brs_fast`?

    python experiments/2026-12-02-mm-fair/run.py --w 2 --depth 1 --games 200 --first-seed 6350000

128², 8 riders (4 lugares cada), `stop_sealed`. Positivo = `mm_brs_fair` à frente (em lugares):

| W | jogos | diferença | à frente / atrás |
|---|---|---|---|
| 1 | 60, profundidade 1 | +0,08 [−0,31; +0,48] | 26 / 32 |
| 4 | 60, profundidade 1 | +0,02 [−0,43; +0,47] | 29 / 26 |
| 16 | 60, profundidade 1 | −0,70 [−1,14; −0,27] | 17 / 39 |
| 2 | 200, profundidade 1 (sementes novas) | +0,10 [−0,11; +0,32] | 104 / 79 |
| 2 | 12, a 0,25 s (sementes novas) | +0,35 [−0,35; +1,02] | 7 / 4 |

Fecham-se na mesma altura: turno mediano 199 contra 196 (`W = 2`) e 203 contra 202 (`W = 16`). O bónus não atrasa os
fechos; com peso grande só piora o jogo.
