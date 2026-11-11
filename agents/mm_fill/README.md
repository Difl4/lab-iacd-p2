# mm_fill

O `mm_paranoid_all`, mas quando fico isolado (nenhum adversário vivo toca a minha região) deixa de
procurar e joga o enchimento de fim de jogo: a jogada que guarda mais células utilizáveis duas jogadas à
frente (`tron.optimized.fill.nb_fill_move`, o mesmo do `mcts`). Isolado, o que os outros fazem já não
muda quanto tempo vivo; o jogo passa a ser o caminho mais longo dentro da minha região. O território só
conta células, por isso a procura entra num beco ou parte a região sem o ver, e gasta 0,75 s numa
decisão que o solver toma em ~1 ms.

**Fontes.** a1k0n, post-mortem do Google AI Challenge 2010 (o enchimento quando os jogadores ficam
separados); `experiments/2026-11-04-rooms-and-solver` (limite das cores e limite da árvore de salas).

**Verificação.** `tests/test_mm_fill.py`: enquanto não está isolado joga como o `mm_paranoid_all`; numa
região fechada com um corredor de becos (16 células, 10 utilizáveis) de um lado e uma sala 2×6 do outro,
vira para a sala em menos de 50 ms, e o `mm_paranoid_all` com 3 rondas vai para o corredor.

**Resultados.** 32 jogos de 17 riders no 128², 1 s: `mm_fill`, `mm_paranoid_all` e 15 `greedy_space` no mesmo jogo
(`experiments/ranking/results/2026-11-10-mm-fill`; jogadas em `data/games`, origem `ranking/2026-11-10-mm-fill`).

| | lugar médio (IC 95%) | vitórias | turnos vivo | jogada p50 |
|---|---|---|---|---|
| `mm_fill` | 2,80 [1,98; 3,86] | 43,8% | 1 318 | 0,6 ms |
| `mm_paranoid_all` | 3,45 [2,50; 4,50] | 37,5% | 1 186 | 750 ms |

Emparelhado por jogo, o `mm_fill` acaba 0,66 lugares à frente, IC 95% [−0,66; 1,94] (à frente em 16, atrás em 13,
3 empates): a favor, mas ainda dentro do ruído. Isolado, joga em ~1 ms em vez de 750 ms. No ranking fica à frente
do `mm_paranoid_all` e do `mm_paranoid`, com um intervalo largo: só se cruzou com os outros modelos através do
`greedy_space`.

Contra o `mm_ordering` e quatro MCTS em 32², 48² e 64² (180 jogos, `experiments/2026-11-10-mm-vs-mcts-sizes`) ficou em
lugar médio 3,72 de 6: atrás do MCTS com `net0` (−0,42) e com `net1` (−0,53), ao nível do `net2` e do MCTS sem rede.
