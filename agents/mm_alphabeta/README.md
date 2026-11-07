# alphabeta

O `agents/minimax` com poda alfa-beta. Escolhe **a mesma jogada** que o minimax padrão e avalia menos
posições. Fora da procura, o código é uma cópia do `agents/minimax/standard.py`, porque os agentes
não se importam uns aos outros. Passo 2 do agente de procura.

## A ideia

A procura leva dois limites ao longo do caminho:

- **α**: o valor que eu (MAX) já tenho garantido noutra jogada ("pelo menos α");
- **β**: o máximo que o oponente (MIN) já me deixa ter ("no máximo β").

- Num nó MIN, se uma resposta do oponente deixa o valor ≤ α, as outras respostas já não interessam:
  eu tenho uma jogada melhor noutro lado.
- Num nó MAX, se o valor chega a ≥ β, o oponente nunca me deixa chegar aqui.

Em ambos os casos os irmãos que faltam são saltados. A avaliação, as regras e a escolha do
oponente são iguais às do minimax (incluindo o Numba em `search.py`). `DEPTH` continua a 1.

## Fontes

| fonte | onde | o que se usou |
|---|---|---|
| Russell & Norvig, *AIMA*, 4.ª ed. | §5.2.3 "Alpha–beta pruning", Figura 5.5, pág. 308 do PDF | o exemplo de porque se pode podar |
| idem | Figura 5.6 e definição de α e β, págs. 309–310 do PDF | o significado de α ("at least") e β ("at most") |
| idem | Figura 5.7, págs. 310–311 do PDF | o algoritmo: `max_value` / `min_value` com α e β |
| idem | §5.2.4 "Move ordering", págs. 311–312 do PDF | a poda depende da ordem das jogadas (próximo passo) |
| a1k0n, post-mortem do Google AI Challenge 2010 | secção "Phase 3: minimax" | também usou minimax com alfa-beta no Tron |

## Resultados

`tests/test_alphabeta.py` compara com o `agents/minimax` em 60 posições de jogos reais (tabuleiros
8–20): a jogada é sempre a mesma e nunca se avaliam mais posições.

| profundidade | posições do minimax | posições do alfa-beta | poupança |
|---|---|---|---|
| 1 ronda | 198 | 137 | 31% |
| 2 rondas | 1502 | 498 | 67% |

Tempo por jogada no 128×128 com 4 riders, em Python: 0,55 s → 0,45 s (com Numba ambos ficam abaixo de 2 ms).

Contra o `greedy_space` (40 jogos, 32×32) o resultado é igual ao do minimax, como tem de ser,
porque as jogadas são as mesmas: rank médio 1,20 [1,12, 1,27] contra 1,80. Só o tempo muda (medido em
Python): p50 de 9,0 para 7,2 ms e máximo de 183 para 144 ms.

    python -m tron.evaluate agents.alphabeta.play:play agents.greedy_space.play:play --games 40 --size 32
