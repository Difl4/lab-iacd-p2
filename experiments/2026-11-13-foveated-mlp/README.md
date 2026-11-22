# A rede que vê mais longe: a MLP foveada (13–22 Nov)

**Pergunta.** A `net1` (a rede que dá os priors à procura) só vê 15×15 células à volta da cabeça. Uma rede que veja
também o resto do tabuleiro, grosseiro ao longe, e as cabeças mais próximas, escolhe melhores jogadas?

**Resposta.** Sim, mas só depois de mudar os alvos de treino. Com os alvos de sempre (as visitas de uma procura de 800
iterações), a informação distante é aprendida e usada, mas não acerta. Com alvos tirados do **valor** de cada jogada
(softmax((q − max q)/τ), τ = 0,01), a MLP foveada passa a acertar muito mais nas posições difíceis. É essa rede, com o
tabuleiro distante em blocos 4×4 (`u4`), que o agente submetido usa na raiz (`agents/mcts/fovea_root.py`,
`agents/mcts/weights/fovea_u4_drift.npz`; as partidas em `../2026-11-20-root-prior`).

## Como se mede: o conjunto de referência

`refset.py`: 600 posições de 40 partidas do ciclo de treino (`refset/`, metade A para escolher pontos de treino, metade B
para reportar; 2/3 «difíceis», onde a net1 não escolhe a jogada da procura forte, 1/3 ao acaso). `refset_v2.py`: as
mesmas posições procuradas duas vezes com 51 200 iterações, guardando as visitas e o valor de cada jogada (`refset_v2/`).
`score_v2.py`: uma jogada **passa** se o seu valor não está claramente abaixo do da melhor (tolerância medida pela
diferença entre as duas procuras, z = 2); o **arrependimento** é o valor da melhor menos o da escolhida.

As procuras de referência usam a net1: medem se uma jogada concorda com uma procura net1 mais funda. Servem para comparar
redes de priors entre si, não para provar que uma rede é melhor que a net1 numa procura; isso só as partidas decidem.

## Resultados (metade B)

Primeiro com a medida antiga (a jogada da procura forte; difíceis / ao acaso), depois `v2` (passa, z = 2).

| passo | resultado | leitura |
|---|---|---|
| janela, cabeças, tabuleiro grosseiro, os dois (alvos = visitas, 100 e 340 jogos) | janela .397/.781; foveada .397/.771 a 340 jogos; 3,4× mais jogos não mudam nada | a informação distante é usada (anulá-la muda 19–26% das jogadas) mas tão vezes mal como bem |
| largura da MLP; CNN na janela 31×31 | 1024-512-256 .385; CNN .408 | não é capacidade |
| **alvos de valor** (τ .01, 340 jogos) | janela .506/.719; **foveada .557/.792** (− foveada em visitas: difíceis +0,161 [+0,083; +0,236]) | a informação distante passa a ajudar (anulada: .557 → .431, 37% das jogadas mudam) |
| as partes, alvos de valor | só cabeças .506/.771; só grosseiro .523/.719; as duas .557/.792 | complementares |
| resolução ao longe (100 jogos) | bandas 2/4/8 .448/.740; **4×4 uniforme .557/.781**; 2×2 .546/.802 | 4×4 chega; 2×2 não cabe em memória a 340 jogos |
| v2, metade B (passa difíceis / ao acaso) | net1 .610/.930; janela (visitas) .730/.930; foveada valor .775/.960; u4 .775/.940 | foveada − net1 difíceis +0,165 [+0,12; +0,21] |
| crescer a região exata anel a anel (`grow_train.py`), CNN recorrente, «glimpses» | decisivas, 20 jogos: região fixa (raio 7 + 2×2) .642, crescer .593 / .580, exata desde o início .574; 100 jogos: fixa .691, exata .642; glimpses sem ganho | o desenho fixo chega |
| alvos P(melhor), re-rotular com 3 200 iterações | abaixo dos alvos de valor | sem ganho |
| o tabuleiro distante visto da raiz (`drift_eval.py`, para a usar abaixo da raiz) | decisivas .660 a 0 lances, dentro do ruído de .685 | pode ser usada em cada nó |
| 16 cabeças em vez de 8 (21 Nov) | 100 jogos .661 / .655; 340 jogos .662 / .650 | sem ganho |
| posições de outros jogos (staff e partidas a 1 s; 840 jogos, 8 sementes) | +0,006 [−0,019; +0,032] | sem ganho |
| uma net1 nova nos alvos de valor (W340, W340V; 22 Nov) | sozinha: difíceis .506 contra .184 da net1; dentro da procura (`varied/net1like/tune_net.txt`): −0,012 e −0,020, pior a partir do turno 300 | a referência é feita com a net1: só partidas decidem (a correr) |

Em partidas, a MLP na raiz: +0,49 lugares [+0,09; +0,88] sobre main em 480 partidas a 800 iterações (arquivo,
`opponent-history/net-arena`), e a série de `../2026-11-20-root-prior`.

## Ficheiros

- `fovea/fovea.py`: as entradas (janela exata, tabuleiro grosseiro por bandas ou blocos uniformes, `FOVEA_LAYOUT`; as
  `FOVEA_K` cabeças mais próximas). `fovea/fovea_train.py`: o treino (alvos visitas, valor, P(melhor)) e a pontuação;
  `fovea/drift_eval.py`, `grow_data.py`/`grow_train.py`, `cnn_train.py`, `rcnn_train.py`, `cnn_score_v2.py`: as
  variantes acima; `varied_shards.py`, `check_varied.py`: posições de outros jogos com os rótulos do ciclo;
  `export_net1.py`, `pick_seed.py`, `night_net1.sh`: a net1 nova. `fovea/run_*.sh`: como cada braço correu.
- `fovea/results*/`, `varied/`: os resultados (um .json por braço: argumentos, curva, metade B).
- `refset.py`, `refset_v2.py`, `score_v2.py`, `score_nets.py`, `score_select.py`, `refset/`, `refset_v2/`: o conjunto de
  referência e a sua pontuação; `curve/split/`: os jogos de treino e de validação.

Os scripts correram numa pasta de dados com esta mesma disposição; os jogos de treino (as amostras do ciclo de
treino, `loop_table/`, vários GB) e os modelos (.pt) não estão no repositório. `score_select.py` importa ainda o código
da rede de tabuleiro inteiro (`wbcode/`, `../2026-11-10-whole-board-net`).
