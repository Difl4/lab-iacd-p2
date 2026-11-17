# mm_maxn

O `mm_table` com **max-n** em vez de paranoico: cada membro da equipa joga para si, não contra nós.

**Porque é que o paranoico é defensivo.** No `mm_table` a equipa escolhe a jogada conjunta que nos dá o valor mais
baixo, mesmo que isso a mate: bate num rasto ou entra na célula para onde vamos, se isso nos prejudicar. Perto da
cabeça de um adversário a procura vê sempre a colisão de frente e foge, por isso nunca se aproxima o suficiente
para fechar ninguém. O Sturtevant diz isto mesmo do paranoico: assume que um jogador aceita uma perda
arbitrariamente grande em troca de uma penalização arbitrariamente pequena para nós (Lecture 9, "Paranoid
Analysis").

**Max-n.** Cada rider tem o seu valor e cada um maximiza o seu (Lecture 8, "Review" e "Maxn"):

- **O valor de cada rider:** o seu território (as células a que chega primeiro); morto, −WIN (pior quanto mais
  cedo); único rider da procura vivo, +WIN.
- **A ordem:** em cada ronda escolhemos nós, depois cada membro vivo, cada um sabendo as jogadas escolhidas antes
  dele (como no `mm_table` a equipa sabe a nossa). Depois movem-se todos ao mesmo tempo.
- **Empates:** contra nós, o jogador da raiz (Lecture 9, "Opponent modeling").

Um adversário que só se importa consigo nunca escolhe morrer para nos matar, a não ser que não tenha alternativa.

**Sem alfa-beta.** Os cortes do alfa-beta precisam de um só valor que um lado sobe e o outro desce. O max-n só pode
podar quando os valores dos jogadores somam uma constante (Lecture 8, "Can we prune in maxn?" e "Shallow pruning"),
e os territórios não somam: os riders fora da equipa também ficam com células. A procura vê todos os nós e por isso
chega menos fundo. É a troca de que fala a Lecture 9: um modelo mais realista dos adversários contra menos
profundidade.

O resto é o `mm_table`: a equipa são os 2 adversários mais próximos, os outros movem-se pela tabela P(seguir em
frente), aprofundamento iterativo, enchimento quando fica isolado, relógio adaptável.

**O que fica de fora.** A avaliação assimétrica (o território da equipa a contar mais, bónus por mortes) não está
em nenhuma das nossas fontes, por isso não entra. A ordenação de jogadas (`best_moves`) também não: sem cortes não
poupa nada.

**O risco.** Um adversário que se atire contra nós (por erro ou de propósito) apanha-nos desprevenidos. E um
paranoico já perdido pode fazê-lo de propósito.

**Fontes.** N. Sturtevant, *AI for Traditional Games*, Univ. Denver, inverno 2013: Lecture 8 (págs. 1–3 do PDF:
max-n, empates, poda) e Lecture 9 (págs. 4–5: análise do paranoico, empates contra a raiz),
`cs.du.edu/~sturtevant/w13-games/Lecture8.pdf` e `Lecture9.pdf`. O max-n é de Luckhardt & Irani 1986, segundo o
resumo da tese do Sturtevant 2003. A tese está na pasta das referências, mas não foi relida para este agente.

**Verificação** (`tests/test_mm_maxn.py`, ainda por correr): com as cabeças a uma célula, o `mm_table` procura a
colisão de frente e o `mm_maxn` não; empates contra nós; os valores de mortos e do último vivo; joga sempre uma
jogada válida.
