# mm_ordering

O `mm_fill` com as jogadas de cada nó ordenadas: primeiro a que foi a melhor ali na profundidade anterior. A
jogada escolhida e o seu valor são os mesmos; o que muda é o número de posições avaliadas, e com isso a
profundidade a que se chega em 0,75 s.

**Porque ajuda.** O alfa-beta só corta um ramo depois de já ter uma boa alternativa: se a melhor jogada de um nó
vier primeiro, as outras cortam-se logo; se vier em último, avaliam-se todas. O aprofundamento iterativo procura a
mesma árvore uma ronda mais funda de cada vez, e a melhor jogada que a profundidade *d* encontrou num nó é o
melhor palpite para a profundidade *d* + 1.

**O critério.** A ordem de um nó vem só do valor que a profundidade anterior deu a cada jogada desse nó:
- num nó meu, vai à frente a minha jogada com o valor mais alto;
- num nó da equipa, vai à frente a jogada conjunta (as jogadas de todos os membros) com o valor mais baixo para mim;
- se o nó foi cortado, vai à frente a jogada que provocou o corte (era a melhor até ali).

Só essa jogada muda de lugar; as outras ficam na ordem fixa de sempre: frente, esquerda, direita (na equipa, as
combinações por essa ordem: (frente, frente), (frente, esquerda), …). Um nó que a profundidade anterior não
alcançou (a última ronda nova) usa só a ordem fixa.

**O que faz.**
1. No fim de cada nó, guarda em `best_moves` a jogada que vai à frente (o critério acima).
2. Na profundidade seguinte, cada nó tenta primeiro essa jogada e depois as outras.
3. A tabela esvazia-se a cada jogada do jogo, porque a raiz muda.

Um nó é identificado pelas jogadas que levam a ele desde a raiz (por exemplo, "eu à esquerda, a equipa (frente,
direita), eu em frente"). Dentro de uma jogada do jogo a raiz é sempre a mesma, por isso o mesmo caminho é sempre a
mesma posição.

**Porque não uma tabela de transposição.** Uma tabela de transposição (com chave Zobrist) reconhece a mesma
posição alcançada por caminhos diferentes e reaproveita o seu valor. No Tron isso quase nunca acontece: o rasto
guarda o caminho, por isso dois caminhos diferentes dão quase sempre tabuleiros diferentes. Reaproveitar valores
entre profundidades também não serve: o valor guardado tem sempre uma ronda a menos do que a procura nova pede, e
as notas de vitória e derrota dependem das rondas que faltam (`mm_delay_loss`). Fica a outra metade da tabela,
que a Chess Programming Wiki diz ser a mais importante: a melhor jogada de cada posição.

**Resultados.** Posições avaliadas em 21 posições de jogos de 17 riders no 128² (equipa de 2), com o aprofundamento
iterativo até 3 rondas:

| rondas | sem ordenação | com ordenação | poupança |
|---|---|---|---|
| 1 | 373 | 373 | 0% (ainda não há profundidade anterior) |
| 2 | 3 419 | 1 527 | 55% |
| 3 | 28 346 | 9 821 | 65% |

Profundidade completa em 0,75 s, em 34 posições do mesmo tipo: em média 3,3 rondas sem ordenação e 3,9 com; mais
funda em 19 posições, igual nas outras 15, nunca menos (a maioria passa de 3 para 4 rondas).

Nos jogos, a ronda a mais ainda não se vê. 32 jogos de 17 riders no 128², 1 s, `mm_ordering`, `mm_fill` e 15
`greedy_space` no mesmo jogo (`experiments/ranking/results/2026-11-10-mm-ordering`; jogadas em `data/games`, origem
`ranking/2026-11-10-mm-ordering`): lugar médio 3,47 [2,45; 4,64] contra 3,11 [2,23; 4,08] do `mm_fill`, 46,9% de
vitórias cada. Emparelhado, o `mm_ordering` fica 0,36 lugares atrás, IC 95% [−1,17; 1,95] (à frente em 13, atrás
em 15, 4 empates): nenhuma diferença que estes jogos consigam medir.

**Fontes.** AIMA 4.ª ed., §5.2.4 (ordenação de jogadas e aprofundamento iterativo); Chess Programming Wiki,
`Move_Ordering.html` (introdução e "Standard techniques": a jogada da variação principal da iteração anterior),
`Transposition_Table.html` ("Hash Move") e `Iterative_Deepening.html` (introdução).

**Verificação.** `tests/test_mm_ordering.py`: em 1, 2 e 3 rondas o valor da raiz é igual ao do `mm_paranoid_all`,
com menos posições avaliadas no total; isolado, enche como o `mm_fill`.
