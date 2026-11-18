# A folha pelo tempo de vida

**Pergunta.** A folha do MCTS (`leaf_value`) ordena os riders pelo território de Voronoi de agora. Na execução semanal 1
fomos sempre o último a ficar isolado (turnos 544–1 373, regiões de 839–1 651 células), e quem nos passou à frente
selou cedo regiões de 2 500–5 200; na partida 1 tínhamos o maior território no turno 200 (4 997) e acabámos fechados
em 1 004. O torneio ordena pela sobrevivência, e quem está isolado vive quase exatamente as células da sua região.
Uma folha que estima o **tempo de vida** de cada rider, e conta uma célula ainda disputada por menos do que uma selada,
joga melhor?

**A folha** (`agents/mcts/standard.py`: `front_territory`, `life`, `life_value`; gémeo `nb_life_value`;
`MCTS_LEAF=life`). Para cada rider, uma só pesquisa em largura a partir de todas as cabeças dá:

- as células a que chega primeiro (o território de sempre);
- a fronteira: dessas células (e da cabeça), as que tocam uma célula livre que não é dele. Fronteira 0 = selado,
  exatamente quando `fill.isolated` o diz (testado).

Tempo de vida estimado: selado, o limite das cores da região (`min(n, 2 · min(pares, ímpares) + 1)`), que o enchimento
atinge quase sempre; ainda em contacto, `0,5 · território + 100`. O valor da folha é o de `leaf_value` com estes tempos
no lugar do território.

## Os pesos, escolhidos nas partidas guardadas

`fit.py` e `rank_fit.py`, sobre as 539 partidas de 128² sem obstáculos de `data/games` (535 de 17 riders, 4 da
execução semanal), uma posição a cada 50 turnos (136 231 riders-posição). Teste = as 55 partidas de semente divisível
por 10. Mede-se a fração de pares de riders (mesma partida, mesmo turno) que a estimativa ordena bem: o que vive mais
tem a estimativa maior. Resultados em `results/fit.txt`.

| estimativa (partidas de teste, 91 821 pares) | pares bem ordenados |
|---|---|
| território (a folha atual) | 0,7068 |
| reta de mínimos quadrados: 0,231 · território + 2,08 · fronteira + 250 | 0,7019 |
| território, com o limite das cores quando selado | 0,7069 |
| **0,5 · território + 100 em contacto, limite das cores selado** (melhor da grelha no treino) | **0,7113** |

- Isolado, um rider vive em mediana 0,99 do limite das cores: o enchimento é quase perfeito.
- A reta de mínimos quadrados ordena **pior**: a inclinação sai achatada pelo ruído. Como a folha só compara riders,
  os pesos escolhem-se pela ordem: uma grelha de `k · território + f · fronteira + c`, a melhor nas partidas de
  treino, medida nas de teste.
- O peso da fronteira quase não conta (−2 a +2 mudam 0,0007 no treino); ficou de fora, para a fórmula ser simples.
  O sinal contraria a ideia inicial: mais fronteira anda com mais espaço aberto, não com mais risco.
- O ganho na previsão é pequeno (+0,0045). O que decide são as partidas.

## Partidas emparelhadas (regra fixada antes dos resultados)

`paired6.sh` (uma partida: `one_game.sh`): a forma do torneio, 6 riders em 128², com 2 lugares de A (o agente por
omissão: `net1`, adversários a ≤ 7 casas pela rede, folha do território), 2 de B (o mesmo com `MCTS_LEAF_B=life`) e 2
`greedy_space`, lugares rodados pela semente. Um núcleo por lugar, **0,25 s por jogada** (`MCTS_BUDGET_S`; o torneio dá
1 s com todos os núcleos), `--stop-sealed`, limite de 3 000 turnos (o guião não diz o número; a partida mais longa da
equipa docente teve 2 688). Por partida, a diferença = lugar médio de A − lugar médio de B (> 0: B melhor).

**Regra:** 48 partidas (sementes 9 910 000–9 910 047). B passa a ser a folha por omissão se o limite inferior do
intervalo de 95% da diferença for > 0. Senão, fica como opção (`MCTS_LEAF=life`) e o agente por omissão não muda.

```bash
CODE=. PY=python OUT=experiments/2026-11-10-life-leaf/results/run1 FIRST=9910000 COUNT=48 PAR=8 BUDGET=0.25 \
  EXTRA_B="MCTS_LEAF_B=life" bash experiments/2026-11-10-life-leaf/paired6.sh
python data/import_games.py paired life-leaf/run1 experiments/2026-11-10-life-leaf/results/run1/seed_*.json \
  --nets play=territory play_b=life --note "..."            # as partidas para o arquivo
python experiments/2026-11-10-life-leaf/report.py          # o resultado, lido do arquivo
```

## Resultados (48 partidas, 196 958 jogadas, 0 incidentes, jogada mais lenta 0,46 s)

**Pela regra, a folha por omissão não muda**: B − A = −0,01 lugares [−0,42; +0,41] (lugar médio A 2,62, B 2,63,
`greedy_space` 5,24). `MCTS_LEAF=life` fica como opção.

A folha faz o que devia, mas isso não dá lugares contra estes adversários. Diferenças emparelhadas por partida (média
dos 2 lugares de cada variante):

| B − A | diferença [IC 95%] |
|---|---|
| turno em que fica isolado | **−145 [−232; −58]** |
| turnos vividos depois de isolado | +134 [−71; +338] |
| turnos vividos no total | −11 [−194; +172] |

- B sela **mais cedo** (mediana no turno 563, contra 768) e uma região que dura mais (mediana 1 411 turnos depois do
  fecho, contra 1 242). O tempo de vida total fica igual: o que ganha na região perde-o por deixar o contacto cedo.
- 12 das 48 partidas chegaram ao limite de 3 000 turnos com vários vivos, que empatam (15 lugares de A, 10 de B). O
  limite muda resultados: falta saber o do torneio.
- A folha custava ~2× a atual nesta execução (384 contra 189 µs por folha, medidos com a máquina ocupada): a tempo
  igual, B fez cerca de metade das iterações. Depois, sem `%` na pesquisa em largura (como `nb_territory`), custa
  1,48× (323 contra 218 µs, máquina livre); as partidas foram jogadas com a versão mais lenta.

**Limites.** Os adversários são cópias nossas e `greedy_space`, não as equipas que na execução semanal selaram cedo
regiões de 2 500–5 200 células; 0,25 s com um núcleo, não 1 s com todos. A pergunta que fica: contra adversários que
selam cedo, selar mais cedo também ajuda? Precisa de um adversário assim (proposta: um agente que sela).

Ver uma partida na janela: `python experiments/2026-11-10-life-leaf/show.py SEMENTE`.

## Execução 2: contra adversários que selam cedo (regra fixada antes dos resultados)

A mesma comparação, com os 2 `greedy_space` trocados por 2 `agents/voronoi_greedy` (o bot de Voronoi a uma jogada,
que ergue paredes e sela cedo regiões grandes, como as outras equipas na execução semanal 1). Agora com a folha sem
`%` (1,48× o custo da atual). 48 partidas, sementes 9 930 000–9 930 047; a mesma regra: B passa a ser a folha por
omissão se o limite inferior do intervalo de 95% de (lugar de A − lugar de B) for > 0.

```bash
CODE=. PY=python OUT=experiments/2026-11-10-life-leaf/results/run2 FIRST=9930000 COUNT=48 PAR=8 BUDGET=0.25 \
  SEATS="agents.mcts.play:play agents.mcts.play:play_b agents.mcts.play:play agents.mcts.play:play_b agents.voronoi_greedy.play:play agents.voronoi_greedy.play:play" \
  EXTRA_B="MCTS_LEAF_B=life" bash experiments/2026-11-10-life-leaf/paired6.sh
```

Resultado: por correr.

## Ficheiros

- `fit.py` (repete as partidas guardadas e ajusta a reta), `rank_fit.py` (a grelha pela ordem), `results/fit.txt`.
  `results/rows.npz` (as posições) fica fora do git: `python fit.py` refá-lo em cerca de 1 minuto.
- `paired6.sh` e `one_game.sh`: o banco de ensaio de 6 riders (serve a outras variantes: `EXTRA_B`, `EXTRA_C`, `SEATS`).
- As partidas: no arquivo, origem `life-leaf/run1`. `results/run1_seats.json`: por lugar, o turno em que ficou isolado,
  os turnos vividos, a jogada mais lenta e os incidentes (o arquivo não os guarda).
- `report.py` (o resultado), `show.py SEMENTE` (uma partida na janela).
