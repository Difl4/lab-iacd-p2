# Vinte MLPs na raiz em vez de uma (3–4 Dez)

**Pergunta.** A MLP foveada que dá os palpites à raiz (`agents/mcts/fovea_root.py`) é uma rede treinada com uma
semente. Redes treinadas da mesma forma com outras sementes erram em posições diferentes. Se a raiz usar a **média
das probabilidades de 20 redes irmãs** (a submetida e 19 treinadas como ela, só a semente muda), o agente joga
melhor?

**Resposta: sim, cerca de 0,9 lugares por partida, em 163 partidas emparelhadas.** Abaixo da raiz fica a MLP
submetida sozinha: 20 redes em cada nó custariam 20 vezes mais por nó e gastariam o orçamento de iterações. Na raiz
custam 20 chamadas de ~0,2 ms por jogada.

## Como se mediu

No campo realista (`experiments/2026-12-01-realistic-field`, no ramo `experiment-writeups`): um lugar em teste e 15
lugares que imitam as outras equipas, calibrados a partir das transcrições oficiais. Cada semente de partida foi
jogada duas vezes, uma com o agente submetido no lugar em teste e outra com a variante, com o mesmo alinhamento, os
mesmos adversários e o mesmo lugar. O resultado é a diferença de lugar em cada par (negativo = a variante acabou
melhor). Os lugares são a medida que decide; o número de turnos que o nosso rider sobrevive foi registado ao lado,
como verificação mais sensível.

## Resultados (95%)

| comparação | pares | lugar (variante − submetido) | melhor / pior / igual | turnos sobrevividos |
|---|---|---|---|---|
| **20 sementes na raiz contra o submetido** | **163** | **−0,89 ± 0,72** | 90 / 61 / 12 | **+114 ± 93** |
| 20 sementes na raiz, uma rede destilada delas abaixo da raiz, contra o submetido | 50 | +0,34 ± 1,32 | 22 / 20 / 8 | −4 ± 164 |
| a mesma, contra as 20 sementes na raiz | 50 | +1,64 ± 1,28 | 18 / 29 / 3 | −200 ± 176 |

Os 163 pares por bloco de sementes (as partidas correram em dois PCs):

| bloco | pares | lugar |
|---|---|---|
| s, PC 1 | 65 | −1,15 ± 1,08 |
| r, PC 1 | 45 | −0,10 ± 1,46 |
| c, PC 2 | 26 | −1,67 ± 1,67 |
| s, PC 2 | 11 | +2,32 ± 2,14 |
| r, restantes | 16 | cerca de −3 |

Os blocos não concordam todos; o total exclui o zero nas duas medidas.

**A rede destilada piorou.** Uma rede do tamanho da submetida, treinada para copiar a média das 20 (concorda com ela
no melhor lance em 94% das decisões, contra 91% da rede submetida), pôs-se abaixo da raiz para levar o ganho a todos
os nós sem custo. Perdeu o ganho todo: ficou igual ao submetido e 1,6 lugares atrás das 20 sementes só na raiz.
Copiar bem a média fora do jogo não fez dela um palpite melhor dentro da procura.

**As posições de referência não o previam.** Nas 162 posições decisivas do conjunto de referência, a média de 20
sementes acerta mais 0,025 lances do que uma semente (dentro do ruído). Só as partidas mostraram o ganho.

**O lugar de partida não explica os resultados.** A vantagem das 20 sementes não muda com o lugar de partida (16
lugares com 5 ou mais partidas: teste de permutação p = 0,63). As duas partidas da mesma semente (mesmo início,
mesmos adversários, agente quase igual) quase não se correlacionam (r = +0,09): o resultado decide-se durante a
partida. Por isso, as partidas em que o submetido acabou invulgarmente bem (lugares 1–3) dão às 20 sementes, na mesma
semente, +3,0 lugares piores, e as em que acabou mal dão −4,3: é regressão à média, não um efeito do início.

## Tempo

`play.py` lançado (`python -m tron.release`), 8 núcleos, 2 partidas de 16 riders até o nosso morrer (2 968
jogadas): nenhum incidente, jogada mais longa 1,451 s (limite 1,5 s), `import play` 0,65 s. As 20 redes custam
~4 ms por jogada, dentro do relógio da procura.

## Ficheiros

- `agents/mcts/weights/fovea_seeds.npz`: as 19 redes irmãs (cada chave empilhada pelas sementes); a semente 0 é
  `fovea_u4_drift.npz`, a submetida.
- `agents/mcts/sharp.py`: `seeds()` e a raiz com a média; `fovea_root.policy` aceita uma lista de redes.
- `tests/test_mcts_root_seeds.py`.
