# mm_brs_value

O [`mm_brs_fast`](../mm_brs_fast) com uma **folha aprendida**: em vez de `território nosso − dos adversários`, o
**lugar final previsto** entre os riders vivos. A procura é a mesma (BRS+, alfa-beta, aprofundamento iterativo em
0,75 s, enchimento quando fica isolado); só muda a folha.

- **A folha** é a `learned_value` de [`agents/mcts/value.py`](../mcts/value.py): território calibrado mais a correção
  de uma MLP (12 → 256 → 128 → 1) que lê os 12 números do passe de território (o nosso território, o do maior e do
  médio adversário, riders vivos, quão cheio está o tabuleiro, se estamos isolados e quantas células ainda enchemos,
  adversários perto, ...). Prevê o nosso lugar entre os riders vivos na folha e põe-no na escala da raiz (os que
  morreram desde a raiz ficam abaixo de nós): 0 = último, 1 = sobrevive a todos. Ganhar e perder são os do
  `mm_brs_fast` (±WIN).
- **Os pesos** vêm de `MM_VALUE` (`play`) e `MM_VALUE_B` (`play_b`), para pôr duas redes na mesma partida. Por omissão,
  `agents/mcts/weights/value_basic.npz`, treinada em partidas do MCTS (`experiments/2026-11-10-leaf-value`). As redes
  treinadas em partidas do minimax estão em `experiments/2026-12-05-mm-learned-leaf/results/nets/`.

**Verificação** (`tests/test_mm_brs_value.py`): a cada profundidade fixa, a mesma jogada e o mesmo valor que o
`mm_brs` com a folha aprendida no lugar do território (em 12², 16² e 128²); o tabuleiro de quem chama fica intacto; a
folha está entre 0 e 1. Em 128² com 14 riders responde em 0,75 s.

**Resultados:** [`experiments/2026-12-05-mm-learned-leaf`](../../experiments/2026-12-05-mm-learned-leaf).

**Fontes.** A folha aprendida segue o Texel tuning e o NNUE (uma avaliação pequena, ajustada a resultados de partidas,
corrida dentro do alfa-beta; Chess Programming Wiki) e o arranque supervisionado do Giraffe (Lai, 2015); o RootStrap,
que reetiqueta as posições com o valor da própria procura, é de Veness, Silver, Uther & Blair (2009). A procura é a
do `mm_brs_fast` (Schadd & Winands, 2011; Esser et al., BRS+).
