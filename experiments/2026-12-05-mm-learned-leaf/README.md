# Uma folha aprendida para o minimax (DL e RL)

**Pergunta.** O `mm_brs_fast` avalia cada folha pelo território (as células a que chegamos primeiro, menos as dos
adversários). Uma rede que prevê o **lugar final** avalia melhor as folhas e faz o minimax jogar melhor? Vale mais
usar a rede de valor que o MCTS já tem ou treinar uma nas partidas do próprio minimax? E aprender por reforço, com a
própria procura a dar os alvos, ajuda?

**Resposta curta.** Não: nenhuma das dez versões ganha ao território à mesma profundidade, e só uma (a 1.ª volta do
ciclo de RL, −0,14 [−0,36; +0,09]) não se distingue dele.
A rede nova prevê o lugar final 18% melhor do que o território calibrado, mas **quase não distingue as três jogadas
de uma posição** (mediana de 0,004 de lugar entre a melhor e a segunda, contra 28 células no território), e a procura
passa a escolher pelo ruído. O RootStrap (RL) corta a diferença para metade (−0,92 → −0,46 lugares); o treino por comparação põe a rede a
ordenar as jogadas tão bem como o território, não melhor, e é a versão mais perto dele (−0,25 [−0,47; −0,02]): com 12
números globais como entrada não há mais a tirar.
Dar-lhe a janela 15×15 à volta da cabeça põe-na a ordenar as jogadas melhor do que o território nas posições de teste
(84,5% contra 76,6%), mas nos jogos dela chega a posições que nunca viu e perde por −0,92; o DAgger corrige isso e
leva a perda para −0,50 [−0,74; −0,26], e uma 2.ª volta já não mexe. A folha aprendida ordena as jogadas pouco melhor
do que contar células, custa mais por folha e não ganha jogos (ver "A seguir").
Porquê (secções 10–13): um professor a 3 rondas quase nunca muda a escolha do de 2; nas posições onde o território
hesita, jogar cada jogada até ao fim mostra que o resultado é caos (uma jogada de um rider a ~104 casas muda o nosso
lugar quase tanto como a nossa); e onde o território parece errar por um gargalo, afinal acerta. A rede rende mais
noutro sítio: a **prever os adversários** dentro da procura (secção 14) acerta em 45% das viragens (3% em frente) e
empata à profundidade 1 (+0,07 [−0,11; +0,24], 400 jogos) e também a tempo (0,75 s: −0,08 [−0,42; +0,26], 100
jogos): não perde nada, mas ainda não ganha.

O agente é o [`agents/mm_brs_value`](../../agents/mm_brs_value): a procura do `mm_brs_fast`, só com a folha trocada
pela `learned_value` de `agents/mcts/value.py` (território calibrado + correção de uma MLP 12-256-128-1 sobre os 12
números do passe de território), com os pesos de `MM_VALUE`.

## 1. As partidas e os dados

- `generate.py`: 1 700 partidas de 8 `mm_brs_fast` em 128², **à profundidade 1** (para caber num dia: 9–16 s por
  partida, contra ~250 s à profundidade 2), `stop_sealed` (quem fica isolado é movido pelo enchimento partilhado).
  `results/games_d1.jsonl.gz` (sementes 7 000 000–7 001 699).
- `dataset.py`: a cada 10 turnos, cada rider vivo ainda não isolado (e até 50 turnos depois de o ficar): os 12
  números, calculados pela **mesma** `value_features` que a folha chama, e o alvo: o lugar final entre os riders
  vivos nesse momento (1 = sobrevive a todos). 346 126 posições; 1 partida em 10 (semente % 10 == 0) fica de fora:
  34 650 posições de teste. Os replays reproduzem os lugares registados (verificado).
- `fit.py`: o treino em NumPy (Adam, lotes de 4 096), a mesma rede do `value.py`; o ficheiro exportado dá na procura o
  mesmo valor que a rede treinada (diferença máxima ~2e-7).

## 2. Prever o lugar final (posições de teste)

| folha | erro quadrático |
|---|---|
| território calibrado | 0,0817 |
| `value_basic` (a rede do MCTS), tal como está | 0,0834 (pior: +0,0017 [+0,0007; +0,0028]) |
| rede nova, a partir do `value_basic` | 0,0672 |
| **rede nova, do zero (`v1_scratch`)** | **0,0666** (−0,0151 [−0,0167; −0,0136]) |

A rede do MCTS foi treinada em posições e desfechos de partidas do MCTS: nas do minimax prevê pior do que o próprio
território. Começar dos pesos dela também não ajuda.

## 3. Jogar (partidas emparelhadas contra o `mm_brs_fast`)

`run.py`: 4 lugares de cada versão em partidas de 8 riders, 128², `stop_sealed`, a profundidade fixa (o tempo não
entra). Negativo = a folha aprendida atrás, em lugares, com intervalo de 95% que reamostra partidas.

| versão | prof. | jogos | diferença | à frente / atrás |
|---|---|---|---|---|
| fase 0: `value_basic` (rede do MCTS) | 1 | 200 | −0,55 [−0,79; −0,30] | 67 / 120 |
| fase 0: `value_basic` | 2 | 100 | −0,42 [−0,74; −0,08] | 40 / 56 |
| fase 1: `v1_scratch` (lugar final, do zero) | 1 | 200 | −0,92 [−1,13; −0,72] | 48 / 139 |
| RootStrap, 1.ª volta (`rs1`) | 1 | 200 | −0,46 [−0,69; −0,22] | 70 / 112 |
| RootStrap, 2.ª volta (`rs2`) | 1 | 200 | −0,52 [−0,77; −0,27] | 69 / 119 |
| **comparação (`c1_warm`)** | 1 | 200 | **−0,25 [−0,47; −0,02]** | 81 / 103 |
| ciclo de RL, 1.ª volta (`rl1`) | 1 | 200 | −0,14 [−0,36; +0,09] | 82 / 101 |
| ciclo de RL, 2.ª volta (`rl2`) | 1 | 200 | −0,56 [−0,79; −0,33] | 67 / 116 |
| janela 15×15 (`w1`) | 1 | 200 | −0,92 [−1,13; −0,71] | 45 / 140 |
| DAgger, 1.ª volta (`dg1`) | 1 | 200 | −0,52 [−0,77; −0,27] | 62 / 126 |
| DAgger, 2.ª volta (`dg2`) | 1 | 200 | −0,50 [−0,74; −0,26] | 70 / 119 |
| rede dos adversários (`mm_brs_opp`) | 1 | 200 | +0,17 [−0,09; +0,42] | 98 / 83 |
| rede dos adversários, outras 200 sementes | 1 | 200 | −0,04 [−0,28; +0,21] | 96 / 88 |
| rede dos adversários + `rl1` na folha | 1 | 200 | −0,50 [−0,72; −0,27] | 67 / 122 |
| **rede dos adversários, a tempo (0,75 s)** | ~2–3 | 100 | **−0,08 [−0,42; +0,26]** | 45 / 43 |

As versões à profundidade 1, menos a fase 0, jogam as mesmas sementes (8 200 000–8 200 199); a porta a tempo joga as
sementes 8 300 000–8 300 099.

## 4. Porque prevê melhor e joga pior

Em 250 posições das partidas, o valor de cada uma das nossas três jogadas à profundidade 1 com cada folha:

| | território | `v1_scratch` |
|---|---|---|
| melhor jogada − segunda (mediana) | 28 células | 0,004 de lugar (1 lugar em 8 = 0,14) |
| jogadas escolhidas (frente / esquerda / direita) | 200 / 18 / 32 | 110 / 65 / 75 |

As duas folhas escolhem a mesma jogada em 51% de 3 388 posições; quando não, a jogada da rede guarda as mesmas
células alcançáveis (só 1 em 1 667 guarda menos de metade): não são cortes à vista, é forma perdida em viragens.
O erro quadrático mede se a rede acerta o lugar **em média**, entre posições muito diferentes; a procura só precisa
que ordene bem posições **quase iguais**, e entre irmãs os 12 números quase não mudam (28 células são ~0,2% do
tabuleiro livre), menos do que o ruído da correção.

## 5. RootStrap (RL)

`rootstrap.py` (Veness, Silver, Uther & Blair, 2009): cada posição de 300 partidas (48 984 procuradas) recebe como
alvo o valor que a procura do `mm_brs_value` lhe dá **à profundidade 2, com a própria rede nas folhas**; a rede
seguinte (`fit.py --target search`, a partir da anterior) aprende esse valor. Os alvos melhoram com a rede: é
bootstrapping. Ganhado e perdido (±WIN) dão 1 e 0; quem já está isolado fica com o lugar final.

A 1.ª volta corta a diferença para metade (−0,92 → −0,46); a 2.ª não acrescenta (−0,52). Prevêem o lugar final um
pouco pior do que a `v1` (0,0699 e 0,0722, nas 30 partidas de teste destas 300), porque aprendem a procura e não o
desfecho. Não corrige a resolução: os alvos vêm de uma procura cujas folhas são a mesma rede grosseira.

## 6. Treino por comparação

`pairs.py`: em 97 910 posições de 600 partidas, a posição a que leva cada uma das nossas jogadas (uma ronda, os
adversários com a primeira jogada segura, como o BRS os supõe quando não respondem) e o **valor exato de cada
jogada** pela procura do `mm_brs_fast` a 2 rondas (todas as respostas, alfa-beta só dentro de cada jogada: os três
valores são exatos, não limites; verificado contra o `search` do `mm_brs_fast` em 164 posições). Pares de jogadas
cujo valor difere ≥ 8 células: 213 474 (21 074 de teste). `fit.py --pairs` soma à perda do lugar final a perda do
RankNet, `log(1 + exp(−100 · (f(melhor) − f(pior))))`.

| | concorda com o professor (pares de teste) | erro no lugar final |
|---|---|---|
| `v1_scratch` | 61,9% | 0,0666 |
| contar as nossas células na posição seguinte | 76,6% | — |
| o primeiro número (território e lugar por território misturados) | 77,2% | — |
| `c1_warm` (a partir da `v1`) | 76,5% | 0,0803 |
| `c1_scratch` (do zero) | 76,2% | 0,0818 |

A rede passa a distinguir as jogadas tão bem como o território, não melhor, e perde quase toda a vantagem a prever o
lugar final. Nas partidas é a melhor das cinco versões, −0,25 [−0,47; −0,02] (contra −0,92 da `v1` nas mesmas
sementes), mas continua atrás do território. Com estes 12 números não há mais a aprender: a ordem do professor depende do que acontece duas rondas
à frente, e nada nas entradas o diz.

## 7. O ciclo completo de RL

`cycle.py` (o ciclo do Expert Iteration, Anthony, Tian & Barber 2017, com o minimax como perito), duas voltas a partir
da `c1_warm`. Em cada volta: 300 partidas novas de 8 `mm_brs_value` **com a rede atual** (profundidade 1); as suas
posições e lugares finais; os pares de jogadas valorizados pela **procura da própria rede** a 2 rondas (o professor é
a rede, não o território: bootstrapping; margem 0,005 de lugar, porque a rede vê diferenças pequenas entre jogadas,
mediana 0,0025); o treino a partir da rede atual com tudo o que se juntou até aí (os dados e os pares do território
de antes ficam); a porta.

| volta | pares de treino | concorda com o professor (teste) | contar células (os mesmos pares) | jogos |
|---|---|---|---|---|
| 1 (`rl1`) | 252 533 | 78,0% | 76,0% | −0,14 [−0,36; +0,09] |
| 2 (`rl2`) | 322 549 | 77,5% | 75,0% | −0,56 [−0,79; −0,33] |

A 1.ª volta é a única versão que não se distingue do território (a diferença para a `c1_warm`, −0,25, está dentro do
ruído das duas). A 2.ª piora: a aprender com a própria procura, a rede aprende também o próprio ruído, e as
diferenças que o professor vê entre jogadas são tão pequenas como as dela. A concordância já não se compara com a
da secção 6: os pares de teste juntam os dois professores.

## 8. A janela à volta da cabeça

O `mm_brs_value` lê uma **rede de janela** quando os pesos têm mais do que as 12 entradas: os 12 números e a janela
15×15 do rider (rastos, as outras cabeças, as células onde podem entrar a seguir, rodada para a frente ficar para cima,
como a da `net1`), 675 células 0/1 sem padronizar, para que a primeira camada só some as células acesas
(`leaf_window`, igual à `nb_rider_window`; `tests/test_mm_brs_value.py`). `add_windows.py` acrescenta as janelas aos
ficheiros de dados e de pares, refazendo as partidas sem repetir a procura; `fit_window.py` treina a partir da `rl1`
com os pesos da janela a zero (antes de treinar é exatamente a `rl1`), nas posições e nos pares de 600 partidas.

| | concorda com o professor (pares de teste) | procura a 1 ronda escolhe a jogada do professor | arrependimento médio (células) |
|---|---|---|---|
| contar células | 76,6% | 69,1% | 21,4 |
| `rl1` (sem janela) | 76,7% | 65,9% | — |
| **`w1` (com janela)** | **84,5%** | **74,2%** | **13,8** |

(2.ª coluna: 1 564 posições de teste em que o professor prefere uma jogada por ≥ 8 células; 3.ª: 2 573 posições de
teste, células que a jogada escolhida perde para a melhor segundo o professor; nenhuma das folhas escolhe uma jogada
em que o professor nos vê morrer.)

A janela é a primeira entrada que dá à rede o que o território não vê, e **mesmo assim a `w1` perde os jogos como a
`v1`** (−0,92 [−1,13; −0,71]). As posições de teste vêm de partidas do minimax a contar células; nas partidas da
própria `w1` (20 partidas da porta, 1 180 posições dos seus lugares) erra mais: o arrependimento médio sobe para 21,2
(o do território nas mesmas posições: 21,2) e as escolhas que perdem mais de 50 células passam de 4,8% (território) a
10,8%. A rede chega a posições que nunca viu e aí extrapola mal: a mudança de distribuição da aprendizagem por
imitação, que o DAgger (Ross, Gordon & Bagnell 2011) corrige.

**Custo por folha** (com a máquina carregada; o que conta é a razão): território 175 µs, rede de 12 números 292 µs,
rede de janela 406 µs (2,3×). Uma ronda a mais custa ~28× (9 s por partida à profundidade 1, 250 s à 2): a janela
deve custar ~¼ de ronda no jogo a tempo.

**O professor a 3 rondas** foi parado: ~5 s por posição com a máquina carregada, 4–5 h para 300 partidas.

## 9. DAgger

`dagger.py`, a partir da `w1`, duas voltas. Em cada volta: 300 partidas de 8 `mm_brs_value` com a rede da volta
anterior (profundidade 1); o professor (a procura do `mm_brs_fast` a contar células, 2 rondas) avalia as três jogadas
de cada posição **a que a própria rede chegou**; a rede continua a treinar em tudo o que há até aí (as 600 partidas
do minimax a contar células e as de todas as voltas); porta de 200 partidas. O professor é o território, não a rede
(foi a rede a ensinar-se a si própria que estragou a `rl2`).

| volta | pares de treino | antes de treinar | depois | contar células (os mesmos pares) | jogos |
|---|---|---|---|---|---|
| 1 (`dg1`) | 357 695 | 77,8% | 82,3% | 80,1% | −0,52 [−0,77; −0,27] |
| 2 (`dg2`) | 527 241 | 80,1% | 81,3% | 80,6% | −0,50 [−0,74; −0,26] |

(Concordância com o professor nos pares de teste de todos os ficheiros dessa volta; "antes" é a rede de partida: a
`w1` na 1.ª volta, que nos pares das 600 partidas do território tinha 84,5%.)

O diagnóstico confirma-se: nas posições a que ela chega, a `w1` ordena as jogadas pior (77,8%) do que nas do
território, e uma volta de DAgger corrige isso e **quase corta a perda para metade** (−0,92 → −0,52). A 2.ª volta já
não mexe: a rede da 1.ª volta quase não estranhava as suas posições (80,1%), e nos jogos fica igual (−0,50). A rede
ordena as jogadas só um pouco melhor do que contar células (81,3% contra 80,6%), custa 2,3× por folha, e continua a
perder ~0,5 lugares. Nenhuma das versões com janela chega à `rl1` (−0,14) ou à `c1_warm` (−0,25).

## 10. Valeria um professor a 3 rondas?

`deeper.py`: 2 posições ao acaso de cada um dos 300 jogos da `dg2` (as posições a que a rede chega), as três jogadas
avaliadas pela procura do `mm_brs_fast` a 3 rondas (~3,7 s por posição), e as mesmas posições a 2 e 1 rondas e pela
`dg2` a 1 ronda. 498 das 516 posições têm escolha (pelo menos duas jogadas em que a procura a 3 rondas não nos vê
morrer).

| quem escolhe | escolhe outra jogada que a de 3 rondas | perde ≥ 8 células (valores a 3 rondas) | escolha fatal | perda média (células) |
|---|---|---|---|---|
| território, 2 rondas | 3,8% | 1,8% | 0% | 0,6 |
| território, 1 ronda | 23,1% | 18,5% | 0% | 35,5 |
| `dg2`, 1 ronda | 25,7% | 17,9% | 0% | 8,8 |

**Não vale a noite:** a 3.ª ronda quase nunca muda a escolha da 2.ª (3,8%, e perde em média 0,6 células), por isso
um professor a 3 rondas ensinaria quase o mesmo que o de 2. O que o território não vê não está uma ronda mais à
frente; está mais longe (os gargalos, que se fecham ao fim de muitas jogadas).

## 11. Cada jogada jogada até ao fim (AggreVaTe)

Todos os professores até aqui contam território; o único sinal de quem ganha era o lugar final de cada posição, que
não distingue as jogadas. `rollouts.py` dá a cada jogada o seu desfecho (Ross & Bagnell 2014; Tesauro & Galperin
1996): em 2 000 posições dos jogos da `dg2` onde o território hesita (as duas melhores jogadas a 2 rondas a menos de
30 células; 58 104 posições assim), o jogo é copiado uma vez por jogada nossa (os outros jogam o que jogaram), e os 8
riders jogam até ao fim como `mm_brs_fast` à profundidade 1. Nota = o nosso lugar final. Uma continuação por jogada
(determinística), 69 min em 8 núcleos.

Em 1 083 das 2 000 posições as jogadas acabam em lugares diferentes, em média 2,8 lugares entre a melhor e a pior.
Lugares perdidos para a jogada que acabou melhor:

| quem escolhe | escolhe a que acabou melhor | lugares perdidos | melhor que ao acaso por |
|---|---|---|---|
| ao acaso (uma jogada segura) | 43,5% | 1,38 | — |
| território, 2 rondas | 45,6% | 1,33 | 0,06 [−0,03; +0,14] |
| território, 1 ronda | 45,3% | 1,31 | 0,07 [−0,01; +0,15] |
| `dg2`, 1 ronda | 45,8% | 1,30 | 0,08 [−0,00; +0,16] |

E a diferença a 2 rondas quase não diz qual acaba melhor: a jogada que o território prefere acaba melhor em 49% dos
pares com diferença até 15 células, 54% entre 15 e 30, 57% acima de 30. Quando o território vê a morte numa jogada
(10 casos), as continuações confirmam-no (lugar 0,21 contra 0,48 nas outras jogadas): as notas medem desfechos reais.

**Leitura.** Nas posições onde a folha decide (as jogadas próximas), a escolha quase não muda o lugar esperado: o que
acontece a seguir é dominado pelo caos de 8 riders (uma jogada diferente muda as procuras de todos e o jogo diverge).
Nem o território nem a rede nem uma folha perfeita teriam ali muito a ganhar, e as notas de uma só continuação são
quase só ruído para treinar. É a razão mais simples para nenhuma folha aprendida ganhar jogos.

## 12. Caos ou ruído?

`noise.py`: em 600 das posições da secção 11, a mesma jogada nossa jogada outra vez até ao fim, com uma única mudança
longe de nós: o rider mais afastado (mediana de 104 casas) joga, nesse turno, outra jogada segura. Repetir sem mudança
nenhuma dá exatamente o mesmo lugar (16/16): o jogo é determinístico.

| o que muda | o nosso lugar muda em | lugares (média) |
|---|---|---|
| uma jogada de um rider a ~104 casas | 36,7% | 0,84 |
| a nossa própria jogada | 41,2% | 0,95 |

**É caos.** Uma jogada de alguém do outro lado do tabuleiro muda o nosso lugar quase tanto como a nossa própria
escolha: nas posições próximas, quase toda a diferença entre as nossas jogadas é o jogo a divergir, não a jogada.
Mais continuações por jogada só confirmariam uma diferença pequena; não há ali muito para a folha aprender.

## 13. Os gargalos são erros do território?

60–68% dos minimax morrem fechados por si próprios (`2026-11-23-mm-deaths`), e o território conta como nossas as duas
partes de uma região presa por uma só casa. `gargalo.py` procura onde o território está confiante e talvez errado:
nas 87 339 posições dos jogos da `dg2`, os factos do gargalo (`plug_facts` de `agents/mcts/value.py`) do filho de cada
jogada; a jogada do território (2 rondas) está **em perigo** quando o gargalo que mais corta está a ≤ 15 passos, corta
≥ 20% da região e ≥ 40 células, e (versão apertada) um adversário lá chega até 2 passos depois de nós. Contra a melhor
jogada (pelo território) que não está em perigo, cada uma jogada até ao fim 4 vezes (a 1.ª como foi, as outras com o
rider seguinte mais afastado a mudar a sua jogada nesse turno, para tirar parte do caos da secção 12).

| versão | posições (jogadas / elegíveis) | lugares que a jogada sem gargalo ganha | diferença do território ≤ 30 células | > 30 células |
|---|---|---|---|---|
| apertada (adversário até 2 passos depois) | 163 / 163 | −0,41 [−0,60; −0,24] | −0,10 [−0,25; +0,02] | −0,63 [−0,94; −0,36] |
| larga (qualquer adversário) | 300 / 1 443 | −0,81 [−1,03; −0,61] | +0,02 [−0,05; +0,09] | −1,55 [−1,92; −1,20] |

**Não são.** Fugir do gargalo acaba pior (melhor em 8–9% das posições, pior em 25–31%); quando o território achava as
duas jogadas próximas, dá o mesmo. O gargalo perto da cabeça é, quase sempre, simplesmente a jogada com mais espaço,
e o território já a escolhe bem: dar os factos do gargalo à rede não lhe ensinaria o que falta.

**Ressalva (6 dez.).** O `plug_facts` (do MCTS) é só um cálculo no grafo das células livres e vale para qualquer
agente. O que limita o teste é a montagem. (1) Depois da jogada, toda a gente acaba o jogo como `mm_brs_fast` à
profundidade 1, que quase nunca fecha um gargalo de propósito: a versão apertada escolhe posições onde um adversário
*pode* lá chegar a tempo, mas nas continuações ninguém o *tenta*. O perigo fica medido contra adversários que não o
atacam; contra o minimax a tempo (2–3 rondas), o MCTS ou as outras equipas, não foi medido. (2) O nosso rider também
continua à profundidade 1, o que afeta as duas jogadas por igual. (3) Quando a jogada sem gargalo tem > 30 células
a menos, perde sobretudo por ter menos espaço; a comparação justa é a coluna "≤ 30 células", que dá empate. (4) O
perigo é medido no filho com os adversários a jogar a primeira jogada segura, não a resposta da procura. Leitura
correta: contra minimax à profundidade 1, fugir de um gargalo não ajuda e, quando custa pouco espaço, dá o mesmo;
contra adversários que fecham gargalos, fica por medir (a seguir, ponto 4).

## 14. Uma rede para os adversários (`mm_brs_opp`)

Nas secções 11–13 a folha não tem mais a dar. A rede pode entrar noutro sítio: no nó dos adversários do BRS, enquanto
um experimenta as suas três jogadas, os outros jogam uma jogada fixa, no `mm_brs_fast` a primeira segura (em frente,
se puder). O [`agents/mm_brs_opp`](../../agents/mm_brs_opp) põe-nos a jogar a **jogada que uma rede prevê** (BRS+,
Esser et al.), sem cortar nada (o `mm_brs_table` também cortava as respostas raras, e perdeu −0,57).

`opp_data.py` tira dos 1 700 jogos de `games_d1` cada rider não fechado de 10 em 10 turnos (263 270 linhas): a sua
janela 15×15, as jogadas livres, as células livres em frente, a jogada da tabela e a jogada que fez. `opp_fit.py`
treina uma MLP 677-128-64-3 (softmax só sobre as jogadas livres). Nos 170 jogos de teste, nas linhas com escolha:

| | acerta na jogada | acerta nas viragens | perda logarítmica |
|---|---|---|---|
| primeira jogada segura | 90,3% | 3% | 0,50 |
| tabela dos hábitos | 90,3% | 6% | 0,34 |
| **rede** | **93,8%** | **45%** | **0,22** |

Sem a jogada anterior como entrada dá o mesmo (93,8%): a janela já a mostra (o rasto atrás da cabeça). Nos jogos,
à profundidade 1 contra o `mm_brs_fast` (tabela da secção 3): +0,17 nas sementes das outras portas, −0,04 em 200
sementes novas, **+0,07 [−0,11; +0,24] nas 400 juntas** (194 à frente, 171 atrás): empata, sem perder nada. Com a
`rl1` na folha também, −0,50: a folha aprendida continua a estragar. À profundidade 1 a jogada prevista só conta na
primeira ronda; a procura a tempo vai a 2–3 rondas, onde conta mais vezes. Por isso a porta a tempo (0,75 s, 100 jogos,
`results/opp1_t075.jsonl.gz`) é a que decide: **−0,08 [−0,42; +0,26]**, 45 jogos à frente, 43 atrás e 12 iguais;
nenhum incidente, jogada mais lenta 0,84 s. Empata também a tempo. Porquê não foi medido: ou o custo da rede (uma MLP
por adversário em cada nó dos adversários) come a profundidade que a previsão ganha, ou uma só jogada fixa por
adversário ainda não muda as escolhas que contam. Não perde: é uma base para
usar a rede de outra maneira (as probabilidades em vez da jogada mais provável, a secção "A seguir").

## 15. Jogadas simultâneas (`mm_brs_sm`), medido pela primeira vez

O [`agents/mm_brs_sm`](../../agents/mm_brs_sm) troca o "jogamos nós, depois eles respondem" do `mm_brs_fast` por uma
matriz das nossas 3 jogadas contra as respostas do BRS, lida sem que ninguém veja a escolha do outro: `nash` (o valor
do jogo de soma zero, Saffidine, Finnsson & Buro 2012) ou `table` (as respostas pesadas pela tabela dos hábitos).
Nunca tinha sido medido. À profundidade 1 contra o `mm_brs_fast`, nas 200 sementes da secção 14 (`play_table` é o
mesmo agente com o modo `table`):

| modo | diferença | à frente / atrás | resultados |
|---|---|---|---|
| `nash` | **0,00 [−0,23; +0,24]** | 95 / 96 | `results/sm_nash_d1.jsonl.gz` |
| `table` | −0,18 [−0,40; +0,04] | 80 / 106 | `results/sm_table_d1.jsonl.gz` |
| `net` | **−0,31 [−0,55; −0,07]** | 81 / 107 | `results/sm_net_d1.jsonl.gz` |

O `nash` empata exatamente; o `table` tende a perder (o intervalo quase exclui 0), como o `mm_brs_table` (−0,57):
pesar as respostas pela tabela, que só acerta em 6% das viragens, não ajuda. Nenhum incidente.

**O modo `net`** pesa as 3 jogadas de cada adversário pelas probabilidades da rede da secção 14 (softmax sobre as
jogadas livres), e os adversários que não ramificam jogam a jogada mais provável segundo a rede, como no `mm_brs_opp`
(`play_net`; `tests/test_mm_brs_sm.py` confirma que as probabilidades são o softmax da rede do `mm_brs_opp`). Com
um modelo melhor do que a tabela, perde mais: **−0,31**, e o intervalo exclui 0. Porquê não foi medido. A
explicação mais provável: com a média, uma resposta perigosa mas rara (o adversário vira para a célula onde vamos
entrar) pesa só a probabilidade que a rede lhe dá, ~5%, em vez de decidir a linha como no paranoico. Quanto mais
confiante o modelo, menos nos protege desses choques. Pesar as respostas pela probabilidade fica por aqui: o modelo
dos adversários só não perdeu quando escolhe uma jogada (secção 14) e o pior caso continua a ser procurado.

## 16. A rede dos adversários treinada noutros jogos

A `opp1` aprendeu com jogos à profundidade 1. `opp_data_more.py` tira as mesmas linhas de mais dois sítios, repetindo
cada jogo a partir das posições iniciais (as classificações repetidas batem com as gravadas em 44/44 e 5/5 jogos):
os **44 jogos semanais das outras equipas** (servidor dos docentes, 1 s, 6–16 riders; sem os nossos lugares; todos os
turnos, 126 833 linhas; a última semana, `weekly/2026-11-21`, fica de fora para teste) e os **100 jogos a tempo**
da porta `opp1_t075` (0,75 s; de 2 em 2 turnos, 170 111 linhas; 1 jogo em 10 fica de fora). `opp_fit.py` treina a
mesma MLP sem a jogada anterior (`--no-prev`, as 677 entradas do `mm_brs_opp`) e avalia cada conjunto de teste à parte
(`--also`). Acerto nas jogadas com escolha:

| | prof. 1 | a tempo (0,75 s) | outras equipas (semana 21) |
|---|---|---|---|
| primeira jogada segura | 90,3% | 75,7% | 72,6% |
| tabela dos hábitos | 90,3% | 75,2% | 72,9% |
| `opp1` (prof. 1) | **93,8%** | 74,9% | 73,6% |
| `opp_t075` (a tempo) | 90,0% | **82,2%** | 73,5% |
| `opp_staff` (outras equipas) | 92,1% | 76,6% | **76,2%** |
| `opp_mix` (as três) | 93,4% | 81,2% | 75,8% |

**A `opp1` não prevê o minimax a tempo**: lá acerta menos do que a primeira jogada segura (74,9% contra 75,7%). A
tempo, com 2–3 rondas, o minimax vira em 24% das jogadas com escolha (à profundidade 1, 10%). Na porta a tempo da
secção 14, os adversários previstos eram portanto outros, o que pode explicar parte do empate. As outras equipas
viram ainda mais (20% das jogadas com escolha) e são mais difíceis de prever: a melhor rede ganha 3,6 pontos à
primeira jogada segura e acerta 31% das viragens. A `opp_mix` fica perto da melhor em cada conjunto.

À profundidade 1, contra o `mm_brs_fast` (cujos adversários jogam à profundidade 1, onde a `opp1` é a rede certa),
o `mm_brs_opp` com a `opp_mix` (`MM_OPP=results/nets/opp_mix.npz`) dá **+0,16 [−0,06; +0,38]** (99 à frente, 84
atrás; `results/opp_mix_d1.jsonl.gz`), tal como a `opp1` (+0,17 nas mesmas sementes): não perde nada. A porta que
decide é a tempo, onde a `opp_mix` prevê 81% contra 75%.

**A tempo** (0,75 s, 100 jogos, as sementes da `opp1_t075`, `results/opp_mix_t075.jsonl.gz`): **−0,10 [−0,43;
+0,24]**, 40 jogos à frente, 50 atrás e 10 iguais; nenhum incidente, jogada mais lenta 0,86 s (parte dos jogos correu a
bateria, sem jogadas mais lentas). Jogo a jogo contra a `opp1` nas mesmas sementes: −0,02 [−0,52; +0,45]. Prever o
minimax a tempo muito melhor (81% contra 75%) não muda os lugares: a rede dos adversários, como jogada fixa dos que
não ramificam, empata com a primeira jogada segura, seja qual for a qualidade da previsão. Uma explicação possível
(não medida): no BRS só um adversário ramifica de cada vez e os outros jogam a jogada fixa durante uma ronda; com
2–3 rondas, o que essa jogada muda nas folhas é pequeno ao lado do que o adversário que ramifica decide.

## Limitações

- **Os dados vêm de partidas à profundidade 1**, um minimax mais raso do que o que joga (~2,7 rondas em 0,75 s):
  posições e desfechos de um jogador mais fraco. Não medido.
- As portas são a profundidade fixa (1, e 2 para a fase 0); nenhuma versão chegou a ser confirmada a tempo, porque
  todas perdem já nas portas rápidas.

## A seguir

1. ~~Medir o `mm_brs_sm` e um modo `net`~~ (secção 15: `nash` empata, `table` −0,18, `net` −0,31).
2. Usar a rede para cortar as respostas que acha improváveis (o `mm_brs_table` fazia-o com a tabela, que acerta em 6%
   das viragens, e perdeu −0,57; a rede acerta em 45%), com porta a tempo.
3. ~~Treinar a rede dos adversários em jogos a tempo e nos das outras equipas~~ (secção 16: a `opp_mix` prevê 81% a
   tempo, contra 75% da `opp1`), e a tempo empata como a `opp1` (−0,10 [−0,43; +0,24]).
4. Os gargalos contra adversários que os fecham (secção 13, ressalva). Repetir o teste com continuações mais fundas
   não chega: um gargalo a ~10 passos só se fecha de propósito vendo ~10 rondas, e o minimax a tempo vê 2–3. O teste
   certo é outro: gargalos muito perto (≤ 3 passos, `--reach 3`), onde um adversário à profundidade 2 já vê a jogada
   que nos fecha, com as continuações à profundidade 2 (`gargalo.py` tem o `MAX_DEPTH = 1` fixo em `play_game`); ou
   continuações jogadas por quem fecha gargalos de propósito (o MCTS, as outras equipas).
5. A folha aprendida fica por aqui: um professor mais fundo (secção 10), as continuações (11–12) e os gargalos (13, contra minimax à profundidade 1)
   mostram que não há muito mais a tirar dela.

## Correr

    python generate.py results/games_d1.jsonl --games 1700 --depth 1 && gzip -9 results/games_d1.jsonl
    python dataset.py results/games_d1.jsonl.gz --out results/data_d1.npz
    python fit.py results/data_d1.npz --out results/nets/v1_scratch.npz --epochs 20
    python run.py --label phase1-v1_scratch --value results/nets/v1_scratch.npz --depth 1 --first-seed 8200000
    python rootstrap.py results/data_d1.npz results/games_d1.jsonl.gz --value results/nets/v1_scratch.npz --n 300 --out results/data_rs1.npz
    python fit.py results/data_rs1.npz --target search --init warm --from results/nets/v1_scratch.npz --out results/nets/rs1.npz --epochs 20
    python pairs.py results/data_d1.npz results/games_d1.jsonl.gz --n 600 --out results/pairs_d2.npz
    python fit.py results/data_d1.npz --init warm --from results/nets/v1_scratch.npz --pairs results/pairs_d2.npz --out results/nets/c1_warm.npz --epochs 20
    python cycle.py --start results/nets/c1_warm.npz --rounds 2
    python add_windows.py data results/data_d1.npz results/games_d1.jsonl.gz --out results/data_d1_w.npz
    python add_windows.py pairs results/pairs_d2.npz results/games_d1.jsonl.gz --n 600 --out results/pairs_d2_w.npz
    python fit_window.py results/data_d1_w.npz --pairs results/pairs_d2_w.npz --from results/nets/rl1.npz --out results/nets/w1.npz
    python run.py --label w1 --value results/nets/w1.npz --depth 1 --first-seed 8200000
    python dagger.py --start results/nets/w1.npz --rounds 2
    python deeper.py results/data_dg2.npz results/games_dg2.jsonl.gz --per-game 2 --net results/nets/dg2.npz
    python rollouts.py results/pairs_dg2.npz results/games_dg2.jsonl.gz --n 2000 --out results/rollouts_dg2.npz --net results/nets/dg2.npz
    python noise.py results/rollouts_dg2.npz results/games_dg2.jsonl.gz --n 600
    python gargalo.py results/pairs_dg2.npz results/games_dg2.jsonl.gz --n 1000 --k 4 --out results/gargalo_dg2.npz
    python gargalo.py results/pairs_dg2.npz results/games_dg2.jsonl.gz --n 300 --k 4 --margin 100000 --out results/gargalo_dg2_wide.npz
    python opp_data.py results/games_d1.jsonl.gz --out results/opp_d1.npz
    python opp_fit.py results/opp_d1.npz --out results/nets/opp1.npz       # (sem a jogada anterior: agents/mm_brs_opp/weights/opp1.npz)
    python run.py --label opp1 --a agents.mm_brs_opp.play:play --depth 1 --first-seed 8200000 --keep results/opp1_d1.jsonl
    python run.py --label sm_nash --a agents.mm_brs_sm.play:play --depth 1 --first-seed 8200000 --keep results/sm_nash_d1.jsonl
    python run.py --label sm_table --a agents.mm_brs_sm.play:play_table --depth 1 --first-seed 8200000 --keep results/sm_table_d1.jsonl
    python run.py --label sm_net --a agents.mm_brs_sm.play:play_net --depth 1 --first-seed 8200000 --keep results/sm_net_d1.jsonl
    python opp_data_more.py --weekly --every 1 --out results/opp_staff.npz
    python opp_data_more.py --games results/opp1_t075.jsonl.gz --every 2 --out results/opp_t075.npz
    python opp_fit.py results/opp_d1.npz results/opp_t075.npz results/opp_staff.npz --also results/opp_staff.npz results/opp_t075.npz results/opp_d1.npz --no-prev --out results/nets/opp_mix.npz
    MM_OPP=$PWD/results/nets/opp_mix.npz python run.py --label opp_mix --a agents.mm_brs_opp.play:play --depth 1 --first-seed 8200000 --keep results/opp_mix_d1.jsonl
    MM_OPP=$PWD/results/nets/opp_mix.npz caffeinate -i python run.py --label opp_mix_t075 --a agents.mm_brs_opp.play:play --seconds 0.75 --games 100 --first-seed 8300000 --keep results/opp_mix_t075.jsonl && gzip -9 results/opp_mix_t075.jsonl
    caffeinate -is python run.py --label opp1_t075 --a agents.mm_brs_opp.play:play --seconds 0.75 --games 100 --first-seed 8300000 --keep results/opp1_t075.jsonl && gzip -9 results/opp1_t075.jsonl

Os ficheiros de posições (`data_d1`, `data_rl*`, `data_dg*`, os `*_w`, `opp_d1`, `opp_staff`, `opp_t075` e os `gargalo_*_scan`) não estão no repositório: refazem-se em
minutos a partir das partidas com `dataset.py` e `add_windows.py`. Os pares do professor e as etiquetas do RootStrap,
que levam horas, estão.

Os números de cada treino estão em `results/fits.jsonl`, os das portas em `results/runs.jsonl`, os do RootStrap e
dos pares em `results/rootstrap.jsonl` e `results/pairs.jsonl`.

## Fontes

- Texel tuning e NNUE (Chess Programming Wiki): uma avaliação pequena ajustada a resultados de partidas, dentro do
  alfa-beta. Lai (2015), *Giraffe*: arranque supervisionado e depois TD.
- Veness, Silver, Uther & Blair (2009), *Bootstrapping from Game Tree Search*: RootStrap e TreeStrap.
- Anthony, Tian & Barber (2017), *Thinking Fast and Slow with Deep Learning and Tree Search*: o ciclo do Expert Iteration.
- Tesauro (1989), *Connectionist Learning of Expert Preferences by Comparison Training*; Burges et al. (2005),
  *Learning to Rank using Gradient Descent* (a perda RankNet); David, Netanyahu & Wolf (2016), *DeepChess*.
- Hinton, Vinyals & Dean (2015), *Distilling the Knowledge in a Neural Network* (a seguir, ponto 2).
- A procura: Schadd & Winands (2011), BRS; Esser et al., BRS+.
