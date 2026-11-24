# mm_brs_fast

O `mm_brs` com a procura toda compilada em Numba, jogada num só tabuleiro a fazer e desfazer jogadas. A procura é a
mesma: Best-Reply Search contra todos os adversários vivos, do mais próximo para o mais longe; no nó dos adversários
cada um experimenta as suas 3 jogadas e os outros jogam a primeira jogada segura (BRS+); alfa-beta; a melhor jogada
ou ramo de cada nó numa profundidade é experimentado primeiro na seguinte; aprofundamento iterativo em 0,75 s; o
enchimento quando fica isolado.

**O que muda é só como se chega a cada nó:**

- **Fazer e desfazer.** O `mm_brs` copia o tabuleiro e os riders em cada nó. Aqui o tabuleiro muda no sítio
  (`nb_step_undoable`, em `tron/optimized/rules.py`) e repõe-se depois de procurar o filho (`nb_undo_step`). O registo
  guarda as cabeças, direções e vivos de antes e as células que passaram de livres a rasto.
- **A árvore compilada.** Uma só função recursiva em Numba (`_max_node`) faz os nós nossos e os dos adversários, em vez
  de funções Python com listas e tuplos.
- **As melhores jogadas lembradas** deixam de ser um dicionário indexado pelo tuplo do caminho e passam a uma árvore de
  índices: `_child[nó, k]` é o nó a que se chega pelo índice k, `_best[nó]` o índice melhor lá encontrado.
- **O relógio** lê-se antes de cada avaliação, como antes, de dentro do código compilado (`objmode`). Acabar o tempo
  liga uma bandeira que desfaz a recursão, porque o código compilado não apanha exceções.

**Verificação.** `tests/test_mm_brs_fast.py`: a cada profundidade fixa do aprofundamento iterativo, a mesma jogada, o
mesmo valor e as mesmas melhores jogadas lembradas que o `mm_brs`, em posições de 12², 16² e 128²; o tabuleiro de quem
chama fica intacto; sem tempo, levanta `OutOfTime` como o `mm_brs`. `tests/test_twins.py`: fazer e desfazer dá o mesmo
estado que o `step` e repõe tudo exatamente, também vários turnos em profundidade.

**Velocidade** (15 posições 128² de `experiments/2026-11-17-mm-opponent-table/depth.py`, 8 riders no início; medido a
24 nov. com um jogo do torneio a correr na mesma máquina):

- a profundidade fixa (1 e 2 rondas, o mesmo trabalho), 1,18× mais rápido que o `mm_brs` (mediana 1,17, de 1,14 a 1,22);
- em 0,75 s chega às mesmas rondas: 2,73 contra 2,80 (mediana 3 nos dois), dentro do ruído.

O ganho é menor que o teto de 1,36×: fora do território das folhas sobra só ~15% do tempo, não 26%. Para ir mais
fundo é preciso baratear o próprio território (a tarefa 6).

**Fontes.** O par fazer/desfazer contra copiar em cada nó é o dos motores de xadrez (Chess Programming Wiki, "Copy-Make"
e "Unmake Move"); recursão e `objmode` na documentação do Numba. O BRS é o do `mm_brs` (Schadd & Winands, 2011).
