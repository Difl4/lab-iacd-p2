# Modelo dos adversários na procura

Partidas animadas e as tabelas das arenas: [`report.html`](report.html) (abrir no browser a partir do clone; o
GitLab mostra o HTML como código).

**Pergunta.** Dentro da procura, em cada iteração cada adversário dá um passo simulado. No agente de antes, a rede
(`net1`) move os adversários a ≤ 7 células e os outros fazem um movimento livre qualquer, ao acaso. Que modelo prevê
melhor o que os outros riders fazem, e com que modelo a procura joga melhor?

**Resposta curta.**

1. **Prever:** uma tabela pequena, P(seguir em frente | jogada anterior, jogadas livres, distância à parede), prevê
   os riders das outras equipas muito melhor do que a nossa rede, e melhor ainda se for ajustada só ao **jogo
   aberto** (antes de o rider ficar sozinho na sua região) e **corrigida para cada adversário** com o que ele faz na
   própria partida.
2. **Jogar (arena a 800 iterações, 201 de 300 partidas, a leitura de confirmação):** a procura com a tabela das
   nossas partidas de treino fica **+1,13 [+0,61; +1,64] lugares** à frente do agente de antes; as outras três
   variantes também ficam à frente. A arena tinha um defeito conhecido (ponto 5).
3. **O que `play()` faz agora** (a tabela das partidas das outras equipas para todos os adversários, e a contagem
   por adversário) **não se distingue em partidas, por agora**: 50 partidas contra os minimax da equipa, onde as
   variantes nossas não se separam (ponto 7). Escolheu-se pelas medições fora das partidas (pontos 2–4) e pelo
   resultado da arena com a tabela das nossas partidas.

## 1. Prever as jogadas (`predict.py`)

Uma **decisão** é um rider vivo com pelo menos duas jogadas livres. Os factos: a jogada anterior (em frente / virou),
quantas jogadas livres tem (2 ou 3), quantas células livres tem em frente antes de uma parede (1, 2, 3–4, 5–8, 9+) e
a equipa. Todos os modelos dão uma probabilidade a "seguir em frente" e dividem o resto por igual pelas viragens
livres; só diferem em P(em frente). A medida é a log-verosimilhança média da jogada feita (mais alta = melhor), em
dias que o modelo não viu.

| modelo | o que é |
|---|---|
| uniforme | 1 / jogadas livres |
| plano | uma taxa para todo o campo |
| Markov | uma taxa por jogada anterior |
| **tabela** (Markov + factos) | uma taxa por (jogada anterior, jogadas livres, parede), puxada para a de Markov onde há poucos dados |
| + equipa: média | a tabela como ponto de partida, movida pelas decisões que esse rider já tomou **nesta partida** (vale 20 decisões) |
| + equipa: desvio | o mesmo, mas as decisões do rider deslocam todas as células da tabela pelo mesmo valor em log-odds: mantém a forma da tabela (um rider visto só em estrada aberta continua a virar ao chegar a uma parede) |
| `net1` | as probabilidades da nossa rede de jogadas para esse rider |

**Primeira versão, partidas inteiras** (treino 9–11 nov., teste 12 nov., 38 967 decisões;
`results/predict_test_2026-11-12.txt`): uniforme −0,837, plano −0,451, Markov −0,369, tabela −0,327, **`net1`
−0,650**. Nas nossas partidas de treino (`results/predict_selfplay.txt`) também: tabela −0,566, `net1` −0,638. A
rede é o pior modelo depois do uniforme. Causas possíveis, **não medidas**: o alvo da rede são as visitas da procura,
não a jogada feita; a janela tem 15 células e nenhuma história.

A jogada anterior pesa muito: depois de seguir em frente, 0,95 de seguir outra vez; depois de virar, 0,51
(`results/table_staff.json`, o campo das outras equipas). Para que lado se vira depende da equipa: P(virar para o lado
com mais estrada livre) vai de 0,20 a 0,82 conforme a equipa, 0,41 no campo sem nós (`turns.py`,
`results/turn_direction.txt`). O modelo não usa isto (divide as viragens por igual).

## 2. Só o jogo aberto

Um rider que já está sozinho na sua região enche-a: é outro hábito, e já não interessa à procura de ninguém. Mas
pesava muito nas tabelas: **29% das decisões das nossas partidas de treino** (2 108 635 de 2 990 527 ficam no jogo
aberto, `results/predict_selfplay_open.txt`) e **cerca de 2/3 nas partidas das outras equipas** (45 204 de 133 548,
`results/predict_staff_open.txt`). `predict.py --open-only` ajusta as tabelas sem essas decisões. A maior mudança, nas
nossas partidas: "virou, 2 livres, estrada aberta" passa de 0,58 para 0,78–0,81.

Nas partidas das outras equipas de 12 nov. (treino 9–11 nov., só jogo aberto, **11 791 decisões**,
`results/predict_staff_open.txt`):

| modelo | log-verosimilhança | só as decisões com 3 livres (8 687) |
|---|---|---|
| Markov | −0,4421 | −0,4909 |
| tabela | −0,4235 | −0,4688 |
| tabela + equipa: média | −0,4123 | −0,4529 |
| **tabela + equipa: desvio** | **−0,4055** | **−0,4482** |

A correção por equipa ajuda mais quem joga de forma muito própria: `ihavenomouthbutimustscream`: Markov −0,909, Markov +
equipa (média) −0,810; para a maioria muda pouco (por equipa: fim de `results/predict_staff_open.txt`).

## 3. As outras equipas não fogem das paredes como nós

P(seguir em frente) com 3 jogadas livres, depois de seguir em frente, por células livres em frente (jogo aberto;
`agents/mcts/weights/straight_*_open.json`):

| parede a | 1 | 2 | 3–4 | 5–8 | 9+ |
|---|---|---|---|---|---|
| outras equipas, 9–12 nov. (45 204 decisões) | 0,54 | **0,78** | **0,82** | 0,88 | 0,93 |
| as nossas partidas de treino (2 108 635) | 0,28 | **0,21** | **0,19** | 0,66 | 0,83 |

Os nossos riders viram a 2–4 células de uma parede; os das outras equipas seguem. Por isso fez-se também uma tabela
**cega às paredes** (`straight_selfplay_open_wallblind.json`: em todas as distâncias, a taxa da estrada aberta), em
que os adversários simulados chegam até às paredes e fecham passagens. Porque é que os nossos viram antes das paredes
não foi medido.

## 4. A tabela envelhece; a contagem por adversário corrige-a

Teste: as partidas de 12 nov. (jogo aberto, 11 791 decisões). Cada linha é a tabela ajustada noutros dados, fixa ou
corrigida durante a partida (`results/staleness_staff_days.txt`, `results/staleness_selfplay_prior.txt`):

| tabela ajustada em | fixa | + equipa: média | + equipa: desvio |
|---|---|---|---|
| 11 nov. (12 028 decisões) | −0,4206 | −0,4119 | **−0,4042** |
| 10 nov. (9 688) | −0,4260 | −0,4160 | −0,4095 |
| 9 nov. (11 697) | −0,4541 | −0,4150 | −0,4243 |
| 9–11 nov. (33 413) | −0,4235 | −0,4123 | −0,4055 |
| 20 partidas nossas de treino (141 983) | −0,4767 | −0,4131 | −0,4273 |

- **Uma tabela fixa perde com a idade** (−0,421 com um dia, −0,454 com três), e a das nossas partidas é a pior: o
  hábito das paredes (ponto 3) não passa para as outras equipas.
- **Com a correção durante a partida, todas ficam perto de −0,41**: o ponto de partida pouco importa quando o modelo
  se adapta.
- **O desvio é o melhor quando a forma da tabela está certa** (as outras equipas, dias recentes) e **pior do que a
  média quando está errada** (as nossas partidas, 9 nov.): mantém a forma, também a errada. Por isso o agente usa o
  desvio com a tabela das outras equipas.

## 5. Arena a 800 iterações: que modelo faz a procura jogar melhor

**Montagem.** 17 riders, 128², partidas emparelhadas: 5 variantes do mesmo agente (`net1`, **800 iterações por
jogada fixas**, uma árvore, uma thread), 3 lugares cada, mais 2 `greedy_space`; lugares rodados pela semente
(9970000…); a partida acaba quando todos estão isolados. 16 partidas ao mesmo tempo no portátil (8 núcleos, as duas
threads de cada): com as iterações fixas, o relógio só decide o limite de 1 s. Só muda o modelo dos adversários
simulados:

| variante | adversários simulados |
|---|---|
| raio 7 (o agente de antes) | a rede move os que estão a ≤ 7 células; os outros ao acaso |
| tabela | todos pela tabela das nossas partidas, jogo aberto (`straight_selfplay_open.json`) |
| tabela cega às paredes | todos por `straight_selfplay_open_wallblind.json` |
| a rede move os 2 mais próximos | os 2 mais próximos que nos alcançam, por caminhos livres; os outros ao acaso |
| a rede move o mais próximo, a tabela os outros | |

**Resultados: 201 de 300 partidas** (a leitura de confirmação, marcada antes para as 200; a final será às 300).
Diferença de lugar médio contra o raio 7 na mesma partida (> 0 = à frente), intervalo de 95%
(`results/arena800_201.txt`):

| variante | lugar médio | diferença |
|---|---|---|
| raio 7 | 8,95 | — |
| **tabela** | 7,83 | **+1,13 [+0,61; +1,64]** |
| tabela cega às paredes | 8,11 | +0,85 [+0,31; +1,38] |
| a rede move os 2 mais próximos | 8,25 | +0,71 [+0,17; +1,24] |
| a rede move o mais próximo, a tabela os outros | 7,85 | +1,10 [+0,56; +1,65] |
| `greedy_space` | 15,03 | −6,08 |

- **As quatro variantes ficam à frente do agente de antes**, todas com o limite inferior > 0. Entre elas não há
  diferença que se possa ler. Às 152 partidas a leitura era a mesma (tabela +1,14 [+0,55; +1,72]).
- **Custo** (`results/move_times.txt`, tempo por jogada a 800 iterações, máquina carregada): raio 7 157 ms, tabela
  160 ms, cega às paredes 157 ms, mas o mais próximo + tabela 213 ms e os 2 mais próximos 253 ms. A 1 s por jogada as
  variantes com a rede nos mais próximos teriam menos iterações do que as outras; a tabela tem as mesmas. 19 jogadas
  passaram de 1 s em 1 522 980 (18 dos 2 mais próximos, 1 do mais próximo + tabela; jogadas em frente).
- Antes, a mesma arena com a tabela ajustada às **partidas inteiras** (`straight_selfplay.json`) parou às 56 partidas
  sem nada separado: tabela +0,32 [−0,64; +1,28], o mais próximo + tabela +0,49 [−0,67; +1,64]
  (`results/arena800_wholegame_table_56.txt`). As duas execuções não estão emparelhadas entre si.

**Defeito conhecido desta arena.** O agente lê a jogada anterior de cada adversário comparando as cabeças com as da
jogada anterior. A célula atrás de uma cabeça é sempre onde ela estava, por isso a leitura dizia sempre "seguiu em
frente" (verificado no motor: 174 jogadas de riders, 40 viragens, 0 lidas). Em todas as variantes com tabela, **o
primeiro passo simulado de cada adversário usou a linha "seguiu em frente"**; os passos seguintes estão certos. O
resultado acima é sobre esse código. Corrigido depois (compara as direções; a memória passou a ser de cada rider
nosso, não do processo inteiro); `MCTS_PREV=0` reproduz o defeito.

## 6. A contagem por adversário dentro do agente

`MCTS_COUNT=s` (`agents/mcts/play.py`, `standard.rider_tables`): entre duas jogadas, o agente vê para onde cada
cabeça foi e, para cada adversário e cada jogada anterior, conta as decisões vistas, quantas foram em frente e
quantas a tabela esperava nessas mesmas situações. Não conta jogadas forçadas nem riders já isolados. A procura lê,
para cada adversário, a tabela deslocada em log-odds pela diferença (o "desvio" do ponto 4, a tabela a valer `s`
decisões; `play()` usa 20, não afinado). Os núcleos da procura leem uma tabela com duas linhas por rider; nada novo
compila durante uma jogada. Custo por chamada com 17 riders no portátil carregado: mediana 2,3 ms, máximo 5,1 ms (só
a tabela: 0,02 ms). Nas partidas a 800 iterações: mediana 146 ms por jogada com contagem, 141 ms sem
(`results/move_times.txt`, ponto 7).

**Levar a contagem para a partida seguinte** (`MCTS_CARRY=w`): se o mesmo processo jogar várias partidas, cada
adversário de uma partida nova começa com `w` decisões às taxas vistas nas partidas anteriores desse processo. Os
lugares são baralhados em cada partida, por isso é uma média do campo, não de cada equipa. Só funciona se o torneio
mantiver um processo para todas as partidas de uma execução; nada do que nos é dado diz se mantém. Está desligado
por omissão; numa primeira partida não há nada para levar, e então é igual à contagem só na partida.

## 7. Arena de contagem: sessões no mesmo processo (`arena/`)

**Uma sessão** (`arena/session.py`) são N partidas seguidas **no mesmo processo**, para que o que os agentes
guardam em memória dure de uma partida para a seguinte, como num torneio que mantenha o processo: 4 partidas numa
execução semanal, 16 na final. Lugares baralhados pela semente de cada partida; cada partida guarda todas as jogadas.
`arena/run_sessions.sh` corre uma sessão por núcleo.

**Os 17 lugares:** 2 de cada variante nossa (`net1`, 800 iterações por jogada):

| variante | adversários simulados |
|---|---|
| raio 7 (o agente de antes) | como no ponto 5 |
| tabela (a base) | a tabela das outras equipas (`straight_staff_open.json`), jogada anterior sempre "em frente" (como a arena do ponto 5) |
| tabela + jogada anterior | a mesma, com a jogada anterior lida corretamente |
| + contagem por adversário | `MCTS_COUNT=20` |
| + contagem levada | `MCTS_CARRY=40` |

e 7 de outros agentes, que o nosso nunca viu: os minimax da equipa `mm_fill` ×2, `mm_ordering` ×2,
`mm_paranoid_all`, `mm_brs` (versões do `main` de 11 nov.), e `greedy_space`.

**Limites:** 10 dos 17 lugares são nossos (no torneio seremos 1 de 17); os minimax jogam com **0,25 s por jogada em
vez dos seus 0,75 s**, para caberem muitas partidas; as versões dos minimax são as de 11 nov.; o código nosso é o
deste ramo sem a sonda (ponto 8), que não muda nada aqui (a sessão para quando todos estão isolados).

**Resultados: 50 partidas, sessões de 16 no desktop** (9 sessões ao mesmo tempo, uma por núcleo; sementes
9990000…). Leitura intermédia. Diferença contra a tabela na mesma partida (`results/count16_50.txt`):

| quem | lugar médio | diferença para a tabela |
|---|---|---|
| tabela | 7,95 | — |
| + contagem por adversário | 7,96 | −0,01 [−1,33; +1,30] |
| + contagem levada | 8,19 | −0,24 [−1,68; +1,19] |
| tabela + jogada anterior | 8,24 | −0,30 [−1,57; +0,97] |
| raio 7 | 8,65 | −0,71 [−2,08; +0,66] |
| minimax `mm_paranoid_all` | 8,82 | −0,88 [−2,50; +0,75] |
| minimax `mm_brs` | 9,21 | −1,26 [−3,09; +0,56] |
| minimax `mm_ordering` | 9,40 | −1,46 [−2,67; −0,24] |
| minimax `mm_fill` | 9,41 | −1,47 [−2,88; −0,05] |
| `greedy_space` | 15,36 | −7,42 |

- **As variantes nossas não se separam**: todos os intervalos contêm o zero, com largura de ~±1,3 lugares. A 13
  partidas a tabela + jogada anterior estava à frente (+1,08 [−1,00; +3,16]); às 50 não está. O que estas partidas
  podem excluir: uma vantagem da contagem sobre a tabela maior do que ~1,3 lugares.
- A tabela fica à frente de dois dos minimax (`mm_ordering`, `mm_fill`, limite superior < 0), que aqui jogam com
  um terço do seu tempo (ver os limites).
- Contagem levada menos contagem, pelo lugar da partida na sessão (`python report.py`): primeira partida −0,72
  [−4,43; +2,98] (9 partidas), partidas seguintes −0,12 [−1,74; +1,50] (41). Não há sinal de que levar ajude.
- Nenhuma jogada passou de 1 s (302 872 jogadas, a mais lenta 340 ms).

As sessões de 4 partidas (uma execução semanal, portátil, sementes 9980000…) começam quando acabar a arena do
ponto 5: ainda não há nenhuma.

## 7b. A procura de cada agente, jogada a jogada (`search_record.py`)

Em `report.html`, secção 3: uma partida real das sessões de contagem (semente 9990064, os nossos 10 riders e os 7
dos outros), o tabuleiro inteiro, turno a turno. Escolhe-se um dos nossos 10 riders e vê-se a sua procura em cada
turno, em duas camadas: **a sua árvore** (onde a procura pôs o nosso rider) e **os adversários que simula** (onde a
procura pôs os outros). Botões para a jogada anterior e a seguinte, e para correr a partida toda.

- **Como:** a partida é refeita e, em cada turno, cada rider nosso que ainda procurava (vivo, não isolado) procura
  outra vez exatamente como na partida: as definições da sua variante (`arena/run_sessions.sh`), a memória dos
  adversários construída pelas mesmas chamadas (`play.opponents_model`), 800 iterações numa árvore com a semente
  tirada da posição. A procura é uma cópia da procura compilada do agente com uma só linha a mais: depois de cada
  turno simulado, +1 na célula onde entrou cada rider vivo, contado à parte para o nosso rider e para os
  adversários simulados. O agente não muda.
- **Verificação:** `test_search_record.py` mostra que a cópia constrói a mesma árvore que a procura do agente, com
  as quatro formas de mover os adversários (raio 7, os mais próximos, tabela, tabela por rider); e cada procura
  refeita tem de escolher a jogada que a partida registou: **4 133 de 4 133** escolheram-na.
- **Os ficheiros:** `results/search_9990064.json` (a partida e as visitas na raiz) e `.npz` (as células de cada
  procura, agrupadas por nível; 4,65 milhões de células dos adversários simulados e 0,26 milhões das árvores,
  3,8 MB). A página leva-as comprimidas e descomprime-as no browser.
- **O desenho:** cada célula com pelo menos 1% das iterações, mais forte quanto mais iterações lá passaram (8
  níveis, escala logarítmica): a árvore na cor da variante, os adversários simulados a roxo. É a primeira partida
  da sua sessão: aí a contagem levada ainda não tem nada para levar e é igual à contagem.

Isto mostra **como** cada modelo dos adversários muda o que a procura olha; se joga melhor só as partidas dizem
(pontos 5 e 7).

## 8. O que `play()` faz agora

Com as suas omissões, `play()` move **todos** os adversários simulados pela tabela das outras equipas (jogo aberto,
9–12 nov.), corrigida para cada adversário pela contagem, e lê bem a jogada anterior; a contagem levada está
desligada. Detalhes e variáveis em [`agents/mcts/README.md`](../../agents/mcts/README.md).

**O que sustenta esta escolha e o que não sustenta.** A arena que ganhou (ponto 5) usou a tabela **das nossas
partidas**, com o defeito da jogada anterior, e só adversários nossos. A tabela das outras equipas e a contagem
escolheram-se pelas previsões (pontos 2–4); nas partidas, as 50 do ponto 7 não as separam da tabela simples. **Não medido:**
a tabela das outras equipas e a contagem a 1 s por jogada; contra as outras equipas; a contagem levada com partidas
suficientes.

## 9. Reproduzir

```bash
# previsões (as partidas da equipa docente e as nossas estão no arquivo, data/games)
python predict.py --open-only --no-net --jobs 8                                  # outras equipas: 9-11 -> 12 nov.
python predict.py --open-only --no-net --train weekly/2026-11-11                 # uma linha da tabela do ponto 4
python predict.py --open-only --no-net --train loop/gen_002 --limit 20           # a das nossas partidas
python predict.py --open-only --no-net --train weekly/2026-11-09 weekly/2026-11-10 weekly/2026-11-11 \
    --test weekly/2026-11-12 --export ../../agents/mcts/weights/straight_staff_open.json
python predict.py --open-only --no-net --train loop/gen_001 --test loop/gen_002 \
    --export ../../agents/mcts/weights/straight_selfplay_open.json \
    --wall-blind ../../agents/mcts/weights/straight_selfplay_open_wallblind.json
python turns.py                                                                  # lado das viragens

# arena de contagem (CODE: uma cópia do repositório; PY: o python dele)
CODE=... PY=... OUT=pasta FIRST=9990000 LEN=16 SESSIONS=27 CPUS="1 2 3" bash arena/run_sessions.sh
python ../2026-11-09-gen3-recipe/paired_report.py pasta --names play=radius7 play_b=table \
    play_c=table+prev play_d=counting play_e=counting+carry --base table

# as partidas das duas arenas guardam-se no arquivo, e o relatório lê-as de lá
python ../../data/import_games.py paired opponent-model/arena800 pasta/seed_*.json \
    --nets play=radius7 play_b=wallblind play_c=nearest2 play_d=table play_e=nearest1+table
python ../../data/import_games.py paired opponent-model/count16 pasta/seed_*.json \
    --nets play=radius7 play_b=table play_c=table+prev play_d=counting play_e=counting+carry
python search_record.py 9990064                                                   # as procuras, turno a turno
python report.py                                                                 # report.html e as tabelas
```

A arena do ponto 5 corre `tron.evaluate` com as variáveis da tabela de montagem: `MCTS_NET_B…E=net1.npz`,
`MCTS_STRAIGHT= MCTS_OPPONENTS=7` (raio 7: neste ramo `play()` já não o faz por omissão), `MCTS_OPPONENTS_X=0` + `MCTS_STRAIGHT_X=<tabela>` (tabela, cega às paredes),
`MCTS_OPPONENTS_X=-2` (os 2 mais próximos), `MCTS_OPPONENTS_X=-1` + `MCTS_STRAIGHT_X=<tabela>` (o mais próximo + a
tabela), `MCTS_ITERATIONS=800 MCTS_THREADS=1 MCTS_PUCT=1.0`, `--stop-sealed --timeout 1`, e `MCTS_PREV=0` para
reproduzir o defeito do ponto 5.

Em `results/predict_selfplay_open.txt` a secção por equipa acaba num erro (a versão de então pedia a `net1` nessa
secção mesmo com `--no-net`; já corrigido). As nossas partidas são de uma só "equipa", por isso não se perde nada.

## A tabela precisa de ser refeita? (22 Nov, `table_refit.py`)

A tabela que o agente usa foi ajustada nas partidas do staff de 9 a 12 Nov (16 partidas). Com 44 no arquivo, ajustes
novos contra ela, nos dias seguintes (decisões das outras equipas antes de isoladas; `results/table_refit.txt`):

| teste | tabela de 9–12 Nov | refeita (até à véspera) | só dias recentes | com a contagem do jogo (20) |
|---|---|---|---|---|
| 21 Nov (13 959 decisões) | −0,704 | −0,673 (+0,031) | −0,664 (+0,040) | −0,654 → −0,652 |
| 20–21 Nov (25 729) | −0,711 | −0,688 (+0,023) | −0,679 (+0,032) | −0,643 → −0,640 |

Sozinha, a tabela refeita prevê claramente melhor, e os dias recentes melhor ainda (as equipas mudam). Mas o agente
ajusta a tabela a cada adversário durante a partida, e com isso a diferença quase desaparece (+0,002 a +0,003). Não
foi mudada: o ganho previsto é pequeno e não está testado em partidas.
