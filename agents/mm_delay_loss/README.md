# mm_delay_loss

O `mm_iterative`, mas uma derrota vale menos quanto mais tarde acontece, e uma vitória mais quanto
mais cedo: derrota `−WIN − rondas que faltavam`, vitória `+WIN + rondas que faltavam`. Antes, quando
todas as jogadas perdiam, valiam todas o mesmo e ficava `forward`, mesmo que batesse logo. Como a
procura é pessimista, essa derrota muitas vezes não é real, por isso aguentar mais dá ao oponente
tempo para errar.

**Fontes.** AIMA 4.ª ed., Fig. 5.3 e §5.3 (págs. 305 e 315 do PDF); a ideia corresponde aos
*mate scores* do xadrez (só referidos em `Transposition_Table.html` da Chess Programming Wiki).

**Verificação.** `tests/test_delay_loss.py`: numa posição perdida (em frente e à esquerda batem logo,
à direita há um beco de 2 células) vira à direita; o `mm_iterative` joga em frente.

**Resultados** (32×32, 20 jogos, V/E/D): contra o `greedy_space` 20/0/0; contra o `minimax` e o
`mm_alphabeta` 19/1/0; contra o `mm_iterative` 2/17/1.
