# mm_ordering

O `mm_fill` com as jogadas de cada nó ordenadas: primeiro a que foi a melhor ali na profundidade anterior. A jogada
escolhida e o seu valor são os mesmos; muda o número de posições avaliadas, e com isso a profundidade a que se chega
em 0,75 s. O alfa-beta corta mais quando a melhor jogada vem primeiro, e a melhor jogada da profundidade *d* é o
melhor palpite para *d* + 1.

**O critério.** Num nó meu vai à frente a minha jogada de valor mais alto; num nó da equipa, a jogada conjunta de
valor mais baixo para mim; num nó cortado, a jogada que provocou o corte. As outras ficam na ordem fixa (frente,
esquerda, direita). Um nó é identificado pelas jogadas desde a raiz, e a tabela (`best_moves`) esvazia-se a cada
jogada do jogo. Não há tabela de transposição: no Tron o rasto guarda o caminho, por isso dois caminhos quase nunca
dão a mesma posição.

**Resultados.** Posições avaliadas em 21 posições de jogos de 17 riders no 128² (equipa de 2):

| rondas | sem ordenação | com ordenação | poupança |
|---|---|---|---|
| 2 | 3 419 | 1 527 | 55% |
| 3 | 28 346 | 9 821 | 65% |

Profundidade completa em 0,75 s (34 posições): 3,3 rondas sem ordenação, 3,9 com; nunca menos.

**Jogos.** Os resultados ainda não decidem nada:

- Contra 15 `greedy_space` no 128² (32 jogos) ficou 0,36 lugares atrás do `mm_fill`, dentro do ruído.
- Contra o `mm_fill` e quatro MCTS em 32², 48² e 64² (180 jogos, `experiments/2026-11-10-mm-vs-mcts-sizes`) ficou
  0,32 lugares à frente do `mm_fill`, IC 95% [−0,08; +0,70]. Em 64² foi +0,96 [+0,30; +1,62] e em 48² −0,32.
- No mesmo torneio não se distingue dos MCTS com rede e fica à frente do MCTS sem rede.

**Fontes.** AIMA 4.ª ed., §5.2.4; Chess Programming Wiki, `Move_Ordering.html` ("Standard techniques"),
`Transposition_Table.html` ("Hash Move") e `Iterative_Deepening.html`.

**Verificação.** `tests/test_mm_ordering.py`: em 1, 2 e 3 rondas o valor da raiz é igual ao do `mm_paranoid_all`,
com menos posições avaliadas; isolado, enche como o `mm_fill`.
