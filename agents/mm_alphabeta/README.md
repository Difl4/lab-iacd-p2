# mm_alphabeta

O `minimax` com poda alfa-beta: a mesma jogada, menos posições avaliadas. α é o que eu já tenho
garantido, β o máximo que o oponente me deixa ter; quando um nó sai do intervalo, os irmãos que
faltam são saltados. O resto é uma cópia do `minimax`.

**Fontes.** AIMA 4.ª ed., §5.2.3, Fig. 5.5–5.7 (págs. 308–311 do PDF).

**Verificação.** `tests/test_alphabeta.py`: mesma jogada que o `minimax` em 60 posições, com −31% de
posições a 1 ronda e −67% a 2.

**Resultados** (32×32, 20 jogos): contra o `greedy_space` 1,25 contra 1,75, igual ao `minimax`;
contra o `minimax` 20 empates (jogam as mesmas jogadas).
