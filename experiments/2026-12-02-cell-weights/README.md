# Aprender por jogo quanto vale cada célula da folha (2–3 Dez)

**Pergunta.** A folha do MCTS conta, para cada rider, as células de Voronoi que alcança primeiro: cada célula vale 1,
e uma célula a igual distância de dois riders não é de ninguém. Os números são intuição. Uma célula disputada não
deveria valer alguma coisa a quem está um pouco mais longe? Uma célula longe não deveria valer menos do que uma
perto? Em vez de escolher, a ideia foi **aprender os pesos com os resultados das partidas**, a jogar no tamanho
real (128×128, 16 riders), com exploração.

**Resposta: em 79 pares de partidas não se detetou nenhum efeito dos pesos.** O teste de declive deu p = 0,853, e os
pesos andaram à volta do ponto de partida, que é a folha do agente submetido. Parado a 3 Dez. Nada mudou no agente.

## Os pesos (`cell_weights.py`, `weighted_leaf.diff`)

Para uma célula cujo rider mais próximo está a d₁ e o segundo a d₂ = d₁ + m, com `fase` = fração do tabuleiro já
ocupada, quatro parâmetros (a₀, a₁, log β, κ×100):

- α = clip(a₀ + a₁ × fase, 0, 1): quanto de uma célula disputada fica com o segundo rider;
- β = e^(log β): quão depressa uma margem m torna a célula do mais próximo;
- κ: quanto a distância desconta uma célula.

O mais próximo recebe (1 − α·e^(−β·m/d₁))·e^(−κ·d₁), o segundo α·e^(−β·m/d₁)·e^(−κ·d₁); um empate dá α/2 a cada
um. O ponto de partida (0, 0, 1, 0) conta **exatamente** as células da folha de território (`test_cell_weights.py`
verifica-o). A folha pesada faz 0,44 das iterações da de território no mesmo tempo, e joga assim.

`weighted_leaf.diff` mostra o que a folha acrescenta ao MCTS (`optimized.nb_weighted_counts`, `nb_weighted_value`,
`play.py`, `standard.py`). A árvore onde correu era o `main` de 1 Dez com o exploit e os parâmetros por lugar do campo
realista; não corresponde a um commit, por isso o diff é sobre essa árvore.

## O método: pares antitéticos (`es_driver.py`)

Em cada ronda, K direções aleatórias e_k (K = 8 nas rondas 0–1, 9 depois). Para cada uma, duas partidas na mesma
semente (os mesmos adversários, os mesmos lugares): uma com θ + σ·e_k e outra com θ − σ·e_k. O resultado do par é
d_k = lugar(−) − lugar(+), positivo quando o lado + ficou à frente. Os pesos andam na direção Σ d_k e_k (normalizada
pela dispersão dos d da ronda).

Cada ronda testa também **se os pesos importam de todo**: a regressão de todos os d até aí nas suas direções (sem
ordenada na origem), com a estatística de Wald contra um qui-quadrado com 4 graus de liberdade. p grande = sem
declive detetável, ou seja, os movimentos são ruído. Os pesos só seriam usados depois de passarem esse teste e de
ganharem ao `sharp` em partidas emparelhadas, num campo com adversários que a evolução nunca viu.

## Para não aprender os adversários em vez das células

| corrida | adversários | destino |
|---|---|---|
| 1 | o campo realista, fixo | descartada (ronda 0 a meio): aprenderia este campo, não o jogo |
| 2 | o campo realista, com os tempos de cada imitador × [0,5; 2] e a mistura com o `voronoi_greedy` ±0,2, sorteados por par (`ES_OPP_SEED`) | descartada |
| 3 | 15 por partida, sorteados de 23 agentes de treino; 9 guardados para teste (os mais fortes: MCP, ihavenomouth, carreta, tron-labs e as famílias de minimax que os imitam) | descartada: guardar só os fortes treina contra jogo fraco |
| **4** | o mesmo, com os 10 de teste **estratificados pela força** (ihavenomouth, carreta, TronGame, overfit, expired e as famílias de minimax que os imitam) | **9 rondas, 79 pares** |

As listas estão em `field_seats_es.py` (`POOL_TRAIN`, `POOL_HELDOUT`, `HELD_TEAMS`).

## Resultado (corrida 4, `results/state.json`, `results/run4.log`)

| ronda | pares até aí | W | p | θ depois da ronda (a₀, a₁, log β, κ×100) |
|---|---|---|---|---|
| 0 | 8 | 1,35 | 0,852 | −0,001; 0,074; 0,939; −0,105 |
| 1 | 16 | 1,49 | 0,829 | 0,002; 0,022; 0,891; −0,093 |
| 2 | 25 | 1,32 | 0,859 | −0,013; 0,000; 0,936; −0,113 |
| 3 | 34 | 1,74 | 0,784 | −0,008; −0,077; 1,005; −0,178 |
| 4 | 43 | 0,24 | 0,993 | 0,012; −0,060; 1,004; −0,040 |
| 5 | 52 | 0,29 | 0,991 | −0,036; −0,081; 1,058; 0,041 |
| 6 | 61 | 1,21 | 0,877 | −0,058; −0,053; 1,144; 0,086 |
| 7 | 70 | 0,64 | 0,958 | −0,020; −0,051; 1,127; 0,142 |
| 8 | 79 | 1,35 | 0,853 | −0,033; −0,008; 1,218; 0,208 |

O p nunca desceu de 0,78. Os pesos finais dão α = 0 (as células disputadas continuam a não ser de ninguém, e com α = 0
o β não conta) e κ = 0,002 (um desconto de distância desprezável): **a folha final é praticamente a de partida**. Não
chegou a ser comparada com o `sharp`.

## Porque parou, e o que fica

- **Custo.** Uma ronda de 16–18 partidas completas demorava 2,5–4,5 h no computador fixo, marcada pela partida mais
  lenta.
  Antes de começar, uma verificação sintética (não guardada) indicava ~200–400 pares para detetar um declive; aos 79 pares o
  teste não mostrava nada a aproximar-se. A decisão (3 Dez) foi usar o tempo nos relatórios.
- **O que se aprende.** Se estes quatro parâmetros mexessem muito no lugar, 79 pares teriam bastado para o ver; o que
  fica excluído é um efeito grande. Um efeito pequeno continua possível, mas precisaria de centenas de pares, e
  qualquer ganho pequeno teria de ser confirmado contra o `sharp` em adversários novos.
- Os resultados contam lugares no campo realista, que veio a revelar-se mais fácil do que o torneio.

## Ficheiros

| ficheiro | o que é |
|---|---|
| `cell_weights.py`, `test_cell_weights.py` | os pesos a partir dos 4 parâmetros; o teste de que o ponto de partida é a folha de território |
| `weighted_leaf.diff` | a folha pesada no MCTS |
| `es_driver.py` | a evolução (pares antitéticos, teste de declive, retoma partidas acabadas) |
| `field_seats_es.py`, `session_field.py` | o campo com os adversários sorteados e os grupos de treino e de teste |
| `results/state.json`, `results/run4.log` | o estado final (θ, todos os d e direções, a história por ronda) |

```bash
CODE=<árvore com a folha pesada> PY=<python> CORES="0 1 2 3" python es_driver.py run --k 9
```
