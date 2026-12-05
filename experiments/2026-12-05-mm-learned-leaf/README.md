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

As versões à profundidade 1, menos a fase 0, jogam as mesmas sementes (8 200 000–8 200 199).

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

## Limitações

- **Os dados vêm de partidas à profundidade 1**, um minimax mais raso do que o que joga (~2,7 rondas em 0,75 s):
  posições e desfechos de um jogador mais fraco. Não medido.
- As portas são a profundidade fixa (1, e 2 para a fase 0); nenhuma versão chegou a ser confirmada a tempo, porque
  todas perdem já nas portas rápidas.

## A seguir

1. **Professor mais fundo.** O professor a 2 rondas é o próprio território, por isso a rede, no máximo, iguala-o.
   Um professor a 3 ou 4 rondas, que conheça os gargalos (`plug_facts`, 60–68% dos minimax fecham-se a si próprios,
   `2026-11-23-mm-deaths`), ensina o que o território não sabe (destilação, Hinton et al. 2015). Custa 4–5 h por
   300 partidas a 3 rondas: uma noite.
2. Partidas à profundidade 2 para os dados.
3. Só depois de uma versão ganhar à profundidade 1: confirmá-la a tempo (0,75 s), onde a janela custa ~¼ de ronda.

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

Os ficheiros de posições (`data_d1`, `data_rl*`, `data_dg*` e os `*_w`) não estão no repositório: refazem-se em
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
