# mm_brs_sm

O `mm_brs_fast` com **jogadas simultâneas**: em cada nó, uma matriz das nossas jogadas contra as respostas dos
adversários, em vez de "jogamos nós, depois eles respondem a ver a nossa jogada".

**O problema.** Os outros minimax deixam os adversários escolher depois de verem a nossa jogada. No Tron toda a gente
joga ao mesmo tempo. Perto de um adversário, o paranoico acha que toda a célula disputada está perdida (o adversário
"sabe" que vamos para lá) e afasta-se.

**A matriz.** Nas primeiras `NASH_ROUNDS` rondas a partir da raiz, as linhas são as nossas 3 jogadas e as colunas as
respostas do BRS (um adversário vivo experimenta uma das suas 3 jogadas, os outros a primeira jogada segura, como no
`mm_brs`). Cada célula é o valor da posição depois de todos jogarem. `MODE` diz como se lê a matriz:

- **`"nash"`** (Saffidine, Finnsson & Buro, AAAI 2012): o valor do jogo de soma zero, a melhor mistura das nossas
  jogadas contra a pior coluna escolhida sem a ver (`nb_matrix_game`: o máximo de uma função côncava e linear por
  partes no simplex está num vértice: uma linha pura, a mistura de duas linhas que iguala duas colunas, ou de três
  que iguala três). Fica entre o valor paranoico (nós primeiro) e o da ordem inversa. Na raiz joga-se a jogada com
  mais peso na mistura. Todas as células se procuram: o corte do artigo (SMAB) poupa muito menos do que o alfa-beta
  (Goofspiel 7: 3,4× menos nós, o mesmo tempo).
- **`"table"`** (`experiments/2026-11-12-opponent-model`): as 3 jogadas de cada adversário pesadas pela tabela
  P(seguir em frente), seja qual for a nossa jogada; uma linha vale o seu pior adversário em média, e fica-se com a
  melhor linha. Uma linha corta-se logo que um adversário a deixa abaixo da melhor até aí.
- **`"net"`**: como o `table`, com as jogadas de cada adversário pesadas pelas probabilidades da rede dos adversários
  do [`mm_brs_opp`](../mm_brs_opp) (softmax sobre as jogadas livres; `MM_SM_OPP`, por omissão
  `../mm_brs_opp/weights/opp1.npz`), e os adversários que não ramificam a jogar a jogada mais provável segundo a
  rede (BRS+).

Abaixo das `NASH_ROUNDS` rondas, o paranoico do `mm_brs` com alfa-beta (sem a ordenação dos lances).
`NASH_ROUNDS = 1` deixa a matriz só na raiz.

**Detalhes de implementação.** Uma só função recursiva compilada (`_node`), com cópias locais da avaliação do
`mm_brs_fast` e do `move_probs` da tabela: uma função recursiva em cache que chamava funções recursivas de outro
módulo, ou o `move_probs` (compilado com o Numba diretamente, fora da pasta de cache de `tron/optimized/_jit.py`),
rebentava (segfault) ao ser lida da cache.

**Profundidade** (8 posições 128² de `experiments/2026-11-17-mm-opponent-table/depth.py`, 0,75 s, medida a 24 nov.
com o torneio a correr na mesma máquina e o processo com `nice`): `mm_brs_fast` 2,12 rondas; `nash` em todas as
rondas 2,00; `nash` só na raiz 2,00; `table` 2,00. A matriz custa ~0,1 ronda aqui.

**Verificação** (`tests/test_mm_brs_sm.py`): o resolvedor dá 0 no par-ou-ímpar e a linha pura num ponto de sela; em
150 matrizes ao acaso, a mistura garante o valor dado e nenhum ponto de uma grelha do simplex faz melhor; com a matriz
só na raiz, o valor de Nash nunca fica abaixo do valor paranoico do `mm_brs_fast`; as duas variantes jogam jogadas
válidas; sem tempo, levanta `OutOfTime`. **Medido** (`experiments/2026-12-05-mm-learned-leaf`, secção 15): à profundidade 1
contra o `mm_brs_fast`, 200 jogos, `nash` 0,00 [−0,23; +0,24], `table` (`play_table`) −0,18 [−0,40; +0,04] e `net` (`play_net`)
−0,31 [−0,55; −0,07].

**Fontes.** A. Saffidine, H. Finnsson, M. Buro, "Alpha-Beta Pruning for Games with Simultaneous Moves", AAAI 2012
(`Referencias Agentes Tron/artigos/Saffidine-Finnsson-Buro_2012_AlphaBeta-Simultaneous-Moves.pdf`);
`experiments/2026-11-12-opponent-model`; as do `mm_brs`.
