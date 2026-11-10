# mcts

Monte-Carlo tree search sobre as nossas jogadas apenas (sugestão do enunciado, §7.3), com o enchimento
de fim de jogo quando ficamos isolados.

**Procura.** Árvore *open-loop*: um nó é uma sequência das nossas jogadas, não um tabuleiro. Cada
iteração repete a posição da raiz; os adversários jogam um movimento aleatório que não bate num rasto.
UCB1 para descer; uma folha vale:

- se morremos: a nossa classificação normalizada exata (como `rules.ranks`);
- se todos os outros morreram: 1;
- senão: metade "quantos adversários vivos têm mais território do que nós", metade a nossa parte do
  território face à média deles. Pesos por afinar — é esta função que uma rede de valor substitui.

`play()` procura por blocos até ao fim do orçamento: 1 s menos uma folga de 20 ms menos o dobro do maior atraso já medido,
para se adaptar a qualquer CPU (`MCTS_BUDGET_S` fixa o orçamento; `MCTS_ITERATIONS` fixa as iterações). Joga o filho mais visitado.
Com `MCTS_REUSE=1`, guarda entre jogadas a sub-árvore da jogada feita e continua-a; por omissão está desligado
(ver abaixo). Vale a pena medir de novo quando os adversários simulados vierem de uma rede em vez do acaso.
`policy()` (os gémeos `standard`/`optimized`) faz 48 iterações fixas, para servir de adversário no `VecTron`.

**Folha pelo tempo de vida** (`MCTS_LEAF=life`, opção; `experiments/2026-11-10-life-leaf`). Em vez do território,
cada rider vale o tempo que se espera que viva: selado (nenhuma cabeça alcança a sua região), o limite das cores da
região; ainda em contacto, `0,5 · território + 100`, pesos escolhidos nas partidas de `data/games` pela ordem dos
riders. Uma célula disputada vale metade de uma selada: é o que deixa a procura preferir fechar uma região grande.
Medido (48 partidas de 6 riders, 0,25 s): sela 145 turnos mais cedo [58; 232], mas o lugar fica igual, −0,01
[−0,42; +0,41]; por isso não é a folha por omissão.
Cada definição pode ser diferente por lugar (`MCTS_LEAF_B`, `MCTS_PUCT_B`, … para `play_b`), para comparar variantes
na mesma partida.

**Fim de jogo.** Quando nenhum adversário vivo toca a nossa região (`tron/standard/fill.py`), deixa de
procurar e joga o movimento que guarda mais células utilizáveis duas jogadas à frente (limite das cores e
limite da árvore de salas; ver `experiments/2026-11-04-rooms-and-solver`). `MCTS_ENDGAME=0` desliga-o.

**Rede: Expert Iteration** (Anthony, Tian & Barber, 2017, *Thinking Fast and Slow with Deep Learning
and Tree Search*). A procura é o "perito" e uma rede pequena o "aprendiz": o MCTS joga partidas, a rede
aprende a imitar as jogadas que a procura prefere (as visitas na raiz) e passa a guiar a procura seguinte
como probabilidades a priori (PUCT, a seleção do AlphaZero). Cada geração joga com a melhor rede, treina
uma nova em todas as partidas até aí, e a nova só a substitui se tiver melhor lugar médio nas mesmas
sementes. Ao contrário do AlphaZero, o valor das folhas continua a ser o território: a rede de valor não o
bateu (abaixo).

A rede segue o Stockfish (NNUE), não o AlphaZero: pequena, feita para o CPU e avaliada dentro da procura
(~9 µs); a primeira camada só soma as entradas não nulas (~3% da janela); e começa supervisionada, em
posições rotuladas pela procura (a geração 0 é o MCTS sem rede). A atualização incremental do NNUE (somar
só as casas que mudaram entre duas posições) não se aplica a uma janela que se move e roda com o rider;
serviria a um mapa do tabuleiro inteiro em coordenadas fixas.

- Entrada: a janela 15×15 do rider (rodada para a frente ficar para cima; rastos, cabeças adversárias,
  casas onde podem entrar) e os riders vivos / 17. MLP 256-128, cabeça de jogada e cabeça de valor.
- `train/generate.py` gera partidas (`--net` para jogar com uma rede); `train/train.py` treina e exporta
  para `weights/*.npz`; `train/loop.py` corre as gerações (retoma onde parou).
- `MCTS_NET=agents/mcts/weights/net0.npz` liga as probabilidades a priori em `play()` (`MCTS_PUCT` a
  constante, 1,0 por omissão). Por omissão (`MCTS_NET` não definida) `play()` usa a `net1` com os adversários a
  até 7 casas movidos por ela (`MCTS_OPPONENTS=7`): a primeira do ranking nos jogos completos
  (`experiments/ranking/ranking.ipynb`; 17 riders, 128², 1 s; entre as três redes a diferença está dentro do
  ruído, todas batem a procura sem rede). `MCTS_NET=` (vazia) dá a procura UCB1 como acima.

Medido no piloto (65 partidas de 17 riders, MCTS a 800 iterações; 7 partidas inteiras de teste):

| | teste |
|---|---|
| jogada mais visitada acertada: rede `net0` | 75,3% |
| … regra "primeira casa livre" | 64,4% |
| erro quadrático do lugar final: rede | 0,084 |
| … território calibrado | 0,073 |

Com 4, 8, 16, 32 e 58 partidas de treino a rede acerta 68%, 70%, 72%, 74% e 75%: ainda sobe, cada vez
menos. Redes maiores (até 2048-1024) e convolucionais (até 64 canais × 4 camadas) não fizeram melhor com
estes dados (74–76%); a janela já põe o rider sempre na mesma posição, que é o que a convolução daria.
Com a rede, uma iteração custa 174 µs em vez de 152 µs (+14%, uma posição de 17 riders, um núcleo).
Ainda não há partidas que digam se a rede torna a procura mais forte.

**Avaliação** (`tron.evaluate`, sementes fixas; o orçamento por relógio faz variar o número de iterações,
por isso as mesmas sementes não repetem os jogos jogada a jogada — comparam-se os intervalos):

| jogos | tabuleiro | lugares | orçamento | fim de jogo | mcts: lugar médio (IC 95%) | vitórias | greedy_space | incidentes |
|---|---|---|---|---|---|---|---|---|
| 48 | 64² | mcts + 3 greedy_space | 0,1 s | não havia | 1,93 [1,69; 2,17] | 37,5% | 2,69 [2,50; 2,88] | 0 |
| 96 | 64² | mcts + 3 greedy_space | 0,1 s | sim | 1,79 [1,64; 1,94] | 42,7% | 2,74 [2,60; 2,86] | 0 |
| 96 | 64² | mcts + 3 greedy_space | 0,1 s | desligado (`MCTS_ENDGAME=0`) | 2,11 [1,94; 2,28] | 27,1% | 2,63 [2,49; 2,76] | 0 |
| 48 | 128², 17 riders | mcts + 16 greedy_space | 0,1 s | sim | 3,79 [2,98; 4,73] | 33,3% | 9,33 [8,98; 9,67] | 0 |
| 48 | 128², 17 riders | 4 mcts + 13 greedy_space | 0,1 s | sim | 4,65 [4,15; 5,16] por lugar | 20,8% por lugar | 10,34 [10,00; 10,70] | 0 |
| 48 | 128², 17 riders | mcts + 16 greedy_space | 0,98 s (adaptável) | sim | 2,89 [2,30; 3,54] | 37,5% | 9,38 [9,04; 9,72] | 0 |
| 48 | 128², 17 riders | mcts + 16 greedy_space | 8500 iterações, árvore reaproveitada (`MCTS_REUSE=1`) | sim | 4,59 [3,58; 5,70] | 25,0% | 9,28 [8,93; 9,62] | 0 |
| 48 | 128², 17 riders | mcts + 16 greedy_space | 8500 iterações, árvore nova (por omissão) | sim | 3,62 [2,82; 4,42] | 37,5% | 9,34 [8,98; 9,68] | 0 |

Com 17 riders, a jogada mediana do mcts demora 0,3 ms: passa a maior parte do jogo isolado, a encher.
Com 0,98 s, a jogada mais lenta demorou 970 ms com 8 jogos em paralelo. 0,1 s contra 0,98 s: os intervalos
ainda se tocam (48 jogos cada). Iterações por jogada em 91 posições de jogos de 17 riders (um processo):
mediana 851 com 0,1 s, 8451 com 0,98 s.

Reaproveitar a árvore: com as iterações fixas (8500 novas por jogada, as mesmas sementes nos dois braços),
a diferença emparelhada por jogo (com − sem) é +0,97 lugares, IC 95% [−0,28; 2,27]; 17 jogos melhores
com, 24 sem, 7 iguais: não há sinal de que ajude. Hipótese, não medida: as estatísticas guardadas foram tiradas com adversários
aleatórios, não com as jogadas que eles fizeram.

A primeira linha foi medida em modo de poupança de energia. Um jogador igual aos outros teria lugar médio
2,5 com 4 riders e 9 com 17. O `greedy_space` é fácil de encurralar: ganhar-lhe é o mínimo, não prova força contra outras equipas.
