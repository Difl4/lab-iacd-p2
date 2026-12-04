# Voltar a medir, no campo realista, três variantes julgadas em campos de clones (2 Dez)

**Pergunta.** Três variantes do MCTS tinham sido julgadas em campos feitos dos nossos próprios agentes: o peso do lugar
0,75 na folha, a MLP da raiz "ensinada" nos erros, e a folha `life`. Esses campos mudam o resultado (ver
[`2026-12-01-realistic-field`](../2026-12-01-realistic-field)). No campo que imita as outras equipas, alguma delas ganha
ao agente submetido (`sharp`)?

**Resposta: nenhuma.** Nenhum intervalo exclui o zero, e as três foram paradas antes do fim previsto:

| variante | o que muda | pares | variante − `sharp` (lugar) | melhor / pior / igual |
|---|---|---|---|---|
| peso do lugar 0,75 | a folha vale 0,75 × lugar previsto + 0,25 × parte do território (no `sharp`: 0,5 / 0,5) | 41 | **+0,59 ± 1,66** | 14 / 22 / 5 |
| MLP ensinada | a MLP da raiz afinada com 717 posições de erros e armadilhas (`teach_pun`) | 68 | **−0,33 ± 1,21** | 33 / 27 / 8 |
| folha `life` | a folha da equipa (células próprias contra disputadas), a 0,636 das iterações | 18 | **+0,97 ± 2,43** | 8 / 9 / 1 |

(negativo = a variante acaba à frente; intervalo de 95% sobre os pares; 0 incidentes; `results/paired.txt`.)

## Como se mediu

- **O campo** é o de `2026-12-01-realistic-field` (versão final), com o lugar em teste a ¼ do orçamento de 1,5 s.
  Cada variante custa o que custa: a folha `life` faz 0,636 das iterações da folha de território no mesmo tempo
  (medido pelo relógio, 1 Dez), por isso joga com 0,636 × ¼.
- **Um braço de base partilhado** (decisão de 2 Dez): as partidas do `sharp` da corrida do exploit
  (sementes 9997000+ no fixo, 9998000+ e 9999000+ no portátil) servem de base a todas as variantes, que jogam as
  mesmas sementes, no mesmo lugar, contra os mesmos 15 adversários. `pairs.py` confirma, par a par, o mesmo lugar e
  os mesmos adversários (`results/pairs_*.json`).
- **Regras de paragem**, fixadas antes de olhar para a variante em causa:
  - peso do lugar: parar aos 50 pares se a estimativa não mostrar um ganho visível (≤ −0,5 lugares). Aos 41 pares
    estava em +0,59; chegar a −0,5 aos 50 exigia que os 9 pares seguintes dessem −5,5 de média (probabilidade
    ~0,001 se a verdade for 0). Parada aos 41; os núcleos passaram para a MLP ensinada e para a base.
  - MLP ensinada: a regra de futilidade das outras corridas (a probabilidade de o intervalo final excluir o zero,
    supondo um ganho verdadeiro de 0,2 lugares). Aos 68 pares: 0,036 com 150 pares, 0,09 com 300. Parada.
  - folha `life`: parada aos 15 pares (+0,77 ± 2,79) para dar os núcleos à evolução dos pesos das células
    ([`2026-12-02-cell-weights`](../2026-12-02-cell-weights)); mais 3 partidas que estavam a meio acabaram depois.

## A MLP ensinada: o ganho que se via nas posições não chega aos lugares

A MLP ensinada vem do estudo das aberturas e dos erros (29–30 Nov): posições onde o nosso agente cometeu um erro que
o levou a ficar fechado, e jogadas que o castigariam. Nessas posições, através da pesquisa (500 iterações, 3 sementes,
137 posições nunca vistas no treino), a taxa de fuga subiu de 0,40 (submetida) para 0,53 (`teach_pun`); afinar só com
as posições normais (controlo) dá 0,43.

Antes de minar mais posições destas, mediu-se a **curva de aprendizagem** (`teach_curve.py`, `learning_curve_summ.py`,
`results/learning_curve.txt`): 6 frações dos dados de treino × 5 sementes, 143 posições de teste.

| linhas de treino | 0 | 72 | 144 | 287 | 430 | 574 |
|---|---|---|---|---|---|---|
| taxa de fuga | 0,322 | 0,333 | 0,354 | 0,392 | 0,422 | 0,462 |

Com 574 linhas, +0,140 [+0,072; +0,208] sobre nenhuma; a curva ainda sobe a direito (~+0,025 por cada 100 linhas),
sem sinais de saturar. Ou seja, mais posições ensinariam mais **nestas posições**. Mas no campo a vantagem foi
diminuindo com os pares: −1,2 aos 45, −0,45 aos 58, −0,33 aos 68. A decisão foi não minar mais: um ganho em posições
escolhidas que não aparece em lugares não paga o custo.

## O que isto quer dizer

- No rastreio dos parâmetros do MCTS (25–27 Nov, num campo dos nossos agentes), o peso do lugar 0,75 tinha dado
  +0,95 [+0,07; +1,82] lugares **a favor** a 1/16 do orçamento e +0,66 [−0,35; +1,68] a ¼; aqui vai para o outro
  lado. A folha `life` também já não tinha ganho no confronto de 4 braços de 1 Dez. Nenhuma das três
  entra no agente.
- O campo final é mais fácil do que o torneio (o `sharp` acaba em ~5,8 em vez de ~7; ver o campo realista). As
  comparações são justas entre os dois braços, mas contra adversários mais fracos do que os reais.
- Com ~4,9 lugares de desvio por par, estes números excluem ganhos grandes, não pequenos: ±1,2 com 68 pares.

## Ficheiros

| ficheiro | o que é |
|---|---|
| `paired_summ.py` | a diferença emparelhada (corre-se como em `results/paired.txt`) |
| `pairs.py` | os pares, por semente, num ficheiro pequeno; verifica o mesmo lugar e os mesmos adversários |
| `teach_curve.py`, `learning_curve_summ.py` | a curva de aprendizagem da MLP ensinada |
| `results/` | os pares por variante, as diferenças, a curva |

Os lugares das variantes (`deployed`, `rw75`, `taught`, `life`) estão em `field_seats.py` de
`2026-12-01-realistic-field`; os pesos da MLP ensinada (`teach_pun.npz`) não estão no repositório.
