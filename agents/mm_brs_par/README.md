# mm_brs_par

O [`mm_brs_fast`](../mm_brs_fast) com a procura repartida pelos núcleos da máquina: **Young Brothers Wait** (YBWC)
no nó dos adversários debaixo de cada jogada nossa da raiz. A procura é a mesma (BRS+, alfa-beta, aprofundamento
iterativo em 0,75 s, enchimento quando fica isolado); muda só quem a faz.

**A ideia.** O alfa-beta é sequencial: cada ramo corta mais por já conhecer o valor dos irmãos. Procurar irmãos ao
mesmo tempo perde cortes. O YBWC procura primeiro, sozinho, o "irmão mais velho" (o ramo que foi o melhor na
profundidade anterior) e só depois reparte os outros pelos núcleos, já com o valor dele como limite. O nó dos
adversários do BRS é largo (3 × adversários: 21 ramos com 8 riders, 45 com 16), por isso há trabalho para todos os
núcleos, e a ordenação do `mm_ordering` faz com que o mais velho seja quase sempre o certo.

- Cada ramo paralelo procura numa cópia do tabuleiro (16 KB), com o fazer/desfazer do `mm_brs_fast` lá dentro.
- Um ramo que começa depois de outros acabarem usa como limite o valor mais baixo encontrado até aí.
- A árvore das melhores jogadas lembradas é partilhada; dois ramos nunca chegam ao mesmo nó, por isso só o contador
  que dá nós novos é atómico (`atomic_add` de `tron/optimized/_jit.py`, o mesmo da árvore partilhada do MCTS).
- O relógio: o código compilado em vários núcleos não pode ler o relógio do Python sem o GIL, por isso um
  `threading.Timer` liga a bandeira de tempo esgotado no fim dos 0,75 s, e a procura lê-a antes de cada avaliação.
- `MM_THREADS` escolhe o número de núcleos (por omissão, os da máquina).

**Verificação.** `tests/test_mm_brs_par.py`: a cada profundidade fixa, a mesma jogada e o mesmo valor que o
`mm_brs_fast` (só a melhor jogada lembrada pode mudar entre ramos de valor igual, o que muda a ordem na profundidade
seguinte, não o resultado). Em 146 procuras (8 e 16 riders em 128², 6 em 24²), nenhuma diferença; com 4 núcleos, a
profundidade fixa, 2,6–2,8× mais rápido.

**Fontes.** Feldmann, Monien, Mysliwietz & Vornberger (1989), *Distributed Game-Tree Search* (YBWC); Marsland &
Campbell (1982), *Parallel Search of Strongly Ordered Game Trees* (dividir depois do primeiro filho, numa árvore bem
ordenada); Brockington (1996), *A Taxonomy of Parallel Game-Tree Search Algorithms* (as perdas de cada método). O
BRS é o do `mm_brs` (Schadd & Winands, 2011). Referências de memória, por confirmar.
