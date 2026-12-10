# O agente MCTS para o Tron, passo a passo

As secções estão por ordem cronológica (a data de cada uma é a do código ou da experiência no repositório). Cada uma
diz **porquê** (o problema ou o resultado anterior que nos levou a tentar), a ideia, como se mediu, o resultado e a
**decisão**. Cada experiência tem uma pasta em `experiments/` com o README completo e, quase sempre, um `report.html`
com partidas animadas. As fontes estão no fim de cada secção e numa tabela no fim do documento.

Convenções usadas em todo o documento:

| termo | significado |
| --- | --- |
| lugar | posição final numa partida (1 = último a morrer, o melhor); a nota do torneio é o lugar médio |
| Δ lugar | lugar da variante menos o lugar da referência na mesma semente; **negativo é melhor** |
| lugares ganhos | o contrário: lugar da referência menos o da variante; **positivo é melhor** (algumas experiências reportam assim, e o texto diz sempre qual) |
| IC 95% | intervalo de confiança de 95% da diferença média; uma variante só substitui a referência se o intervalo excluir o zero |
| partida emparelhada | a mesma semente (mesmo tabuleiro inicial, mesmos adversários) jogada duas vezes, mudando só o nosso agente |
| iteração | uma descida da árvore, da raiz até uma folha, com a avaliação e a retropropagação |

Resumo:

| quando | secções | o que se fez |
| --- | --- | --- |
| 4–7 nov | 1–4 | MCTS open-loop com UCB1 e folha pelo território; Numba; enchimento de fim de jogo; orçamento pelo relógio |
| 4–9 nov | 5 | Expert Iteration: a `net0`, a `net1` e a `net2` como priors (PUCT) |
| 8–10 nov | 6–7 | onde perdemos (detetor de erros, verificação na raiz); valor das folhas aprendido, folha `life`, c_puct |
| 8–12 nov | 8 | ver mais longe: CNN do território, janela maior, rede de tabuleiro inteiro (NNUE) |
| 12–14 nov | 9 | o modelo dos adversários: uma tabela P(em frente) em vez da rede |
| 13–22 nov | 10 | a MLP foveada: exato perto, grosseiro longe, e o alvo de valor |
| 14–20 nov | 11–12 | sem território nenhum: AlphaZero em 32×32 e o aluno |
| 17–22 nov | 13 | o espaço que não guardamos: adversários hostis, rollout, folha `life` |
| 20–23 nov | 14 | a MLP na raiz e abaixo dela, o k ao longo da partida, uma árvore partilhada pelos 8 núcleos (`sharp`) |
| 25 nov | 15 | o release selado, depois de um dia fora do torneio |
| 24–25 nov | 16 | a margem e a direção dos adversários |
| 1–3 dez | 17–19 | o campo realista; reconhecer o `voronoi_greedy`; reverificar no campo; pesos das células |
| 3–4 dez | 20 | a média de 20 MLPs na raiz: a versão submetida |
| — | 21–23 | o MCTS contra os minimax da equipa, o torneio, o que ficou por fazer |

**O fio condutor.** Até 9 nov. construímos a procura e o ciclo de Expert Iteration, e a rede ganhou à procura sem
rede. O ciclo parou de melhorar na geração 1, e as derrotas vinham quase todas de nos fecharmos a nós próprios. Havia
duas suspeitas: **a rede vê pouco** (15×15 de 128×128 células) e **o valor das folhas nunca aprende**. De 8 a 22 nov.
testámos as duas. O valor aprendido previa melhor e não jogava melhor (secções 7, 12). Ver o tabuleiro inteiro em
resolução total era lento demais (secção 8). O que resultou foi a fóvea, exata perto e grosseira longe, com o valor
de cada jogada como alvo (secção 10). Em paralelo, trocar a rede por uma tabela simples para mover os adversários
simulados ganhou 1,13 lugares (secção 9). Desde 20 nov. cada peça entrou no agente só depois de partidas emparelhadas
(secções 14, 20). Em dezembro, um campo de teste que imita as outras equipas mostrou que os campos feitos de cópias
nossas enganavam (secção 17), e foi nesse campo que se mediu a última mudança.

**Todas as experiências decididas em partidas, num só gráfico.** Cada linha compara uma variante com a referência
da altura, na convenção Δ lugar (negativo é melhor), já convertida nas experiências que reportavam lugares ganhos.
As cinco primeiras estão no agente submetido; a árvore partilhada entrou pela profundidade, não por ter ganho
lugares (secção 14).

<!--FIG:forest-->

---

## 1. MCTS open-loop sobre as nossas jogadas — `agents/mcts/` (4 nov)

**Porquê.** O enunciado (§7.3) sugere um Monte-Carlo tree search sobre as nossas jogadas apenas. Com 16 motas há
3¹⁵ ≈ 14 milhões de combinações de jogadas dos outros por turno: o minimax tem de reduzir o jogo a dois jogadores ou
a um pior caso. Um MCTS pode **amostrar** os adversários em vez de os enumerar.

**Ideia.** A árvore só ramifica nas nossas 3 jogadas. Um nó é "uma sequência das nossas jogadas", não um tabuleiro
(*open-loop*): em cada iteração os adversários são sorteados de novo, e o valor de um nó é a média sobre muitos
futuros sorteados. Uma iteração tem quatro fases:

```
            raiz (N=40)
          /     |      \
        F       E       D        1. seleção: a jogada com maior pontuação
      (22)    (12)     (6)       2. simular um turno: adversários sorteados + a nossa jogada
     /   \                       3. expansão: cria um nó novo e para
   FF     FE                     4. avaliar a folha e somar o valor a todo o caminho
  (11)   (10)
```

- **Seleção:** UCB1, `Q + 0,5 · √(ln N / n)`.
- **Folha:** metade "quantos adversários vivos têm mais território do que nós", metade a nossa parte do território face
  à média deles. O território (Voronoi) dá cada célula livre a quem lá chega primeiro, por uma BFS a partir de todas as
  cabeças ao mesmo tempo (`nb_territory`). Se morremos pelo caminho, a folha vale o lugar exato com que morremos.
- **Escolha:** o filho da raiz com mais visitas.
- **Adversários simulados:** de início, uma jogada ao acaso que não bate num rasto.

**Resultados.** Contra 3 `greedy_space` (o baseline do enunciado) em 64×64, 0,1 s por jogada, 48 partidas: lugar médio
1,93 [1,69; 2,17] contra 2,69 para o `greedy_space`. Em 128×128 contra 16 `greedy_space`: 3,79 [2,98; 4,73] a 0,1 s e
2,89 [2,30; 3,54] a ~1 s.

**Fontes.** Enunciado do projeto, §7.3; Browne et al. 2012, §3 (UCT) e §4.8 (open-loop); Kocsis & Szepesvári 2006
(UCB1 aplicado a árvores).

---

## 2. A procura em Numba e as estruturas de dados (4 nov)

**Porquê.** Cada iteração calcula o território, uma BFS sobre até 16 384 células. Em NumPy uma procura fazia poucas
centenas de iterações por segundo. Tudo o que se ganha em velocidade vira mais iterações no mesmo segundo.

**Ideia.** Cada função existe duas vezes: legível em `tron/standard/` e compilada com Numba em `tron/optimized/`, com o
mesmo resultado (os testes comparam as duas, jogada a jogada, com o motor de referência). O estado são 5 arrays de
inteiros; a árvore também é só arrays (um nó é um número de linha; `child`, `visits`, `value`, `prior`).

**Experiências** (`experiments/2026-11-04-bitboards`, `2026-11-04-incremental-space`):

- **BFS sem `%`:** a volta ao toro por comparação em vez de módulo: 2× no espaço e 1,4–1,8× no território.
- **Bitboards** (uma linha de 128 células em 2 palavras de 64 bits): só ganham no turno 10; a partir do turno 100 ficam
  a 0,5–0,8× do BFS, porque as regiões ficam longas e estreitas. Não entraram.
- **Rust:** ~1,5–2× mais rápido do que o Numba sem `%`, mas obrigaria a compilar e enviar binários para uma máquina que
  não controlamos. Ficou o Numba.
- **Espaço incremental:** 99,4% das células tomadas não partem a região, e o espaço é só S − 1; uma verificação local
  evita recontar nesses casos.

**Resultados.** O Numba é 158–269× mais rápido do que o NumPy (`python -m tron.bench`). Com um núcleo e ~1 s, a procura
faz em mediana 8 451 iterações por jogada.

**Fontes.** Lam, Pitrou & Seibert 2015 (Numba).

---

## 3. Enchimento de fim de jogo (4 nov)

**Porquê.** Entre os turnos 250 e 500 quase todas as motas ficam isoladas numa região. A partir daí ninguém nos tira
espaço e ganha quem enche melhor: um problema de caminho mais longo, que uma procura com folha pelo território não
resolve bem (o território já não muda entre jogadas).

**Ideia** (`tron/optimized/fill.py`, `experiments/2026-11-04-rooms-and-solver`). Quando nenhum adversário vivo toca a
nossa região, deixa de procurar e joga o movimento que guarda mais células utilizáveis duas jogadas à frente, com dois
limites:

- **limite das cores:** num tabuleiro de xadrez cada passo muda de cor, por isso não se usam mais do que
  2·min(pretas, brancas) + 1 células;
- **árvore de salas:** as células de corte separam a região em salas; entrar num corredor sem volta perde as outras.

**Resultados.** Enche 0,985 da região. Contra 3 `greedy_space` em 64×64 (96 partidas): 1,79 [1,64; 1,94] com o
enchimento, 2,11 [1,94; 2,28] sem ele. Fica no agente; custa ~0,3 ms por jogada.

**Fontes.** a1k0n, post-mortem do Google AI Challenge 2010 (enchimento por paridade de cores e componentes
articuladas).

---

## 4. O orçamento pelo relógio e a árvore nova a cada jogada (nov)

**Porquê.** Um número fixo de iterações ou é lento demais numa máquina ou desperdiça tempo noutra. E exceder o tempo
conta como `forward`, que muitas vezes é morrer.

**Ideia** (`agents/mcts/play.py`, `budget`). A procura corre por blocos até um prazo: o limite (1 s, depois 1,5 s) menos
uma folga fixa de 50 ms menos o dobro do maior atraso já medido neste processo. Cada bloco gasta 1/4 do tempo que falta,
à velocidade mais lenta observada recentemente. Tudo o que é pesado (compilar, ler pesos, reservar a árvore) acontece
no import.

Cada peça veio de uma falha medida: com uma folga de 20 ms sobraram só 18,7 ms no relógio do organizador (9 nov.);
blocos fixos de 16 iterações perdiam 19% das iterações no custo de lançar; blocos pela velocidade média chegaram a
passar 132 ms de um prazo de 0,9 s; uma procura cujos primeiros blocos foram todos mortes (iterações baratas) passou
650 ms do prazo, por isso a velocidade conta também o custo de uma folha.

**Reaproveitar a árvore** (`MCTS_REUSE=1`). Guardar entre jogadas a sub-árvore da jogada feita, a 8 500 iterações, em
48 partidas de 17 riders: lugar 4,59 [3,58; 5,70] contra 3,62 [2,82; 4,42] com a árvore nova (+0,97, IC [−0,28; +2,27]).
Hipótese, não medida: os adversários reais não fizeram o que a sub-árvore sorteou, e as estatísticas antigas enganam.
**Decisão:** a árvore começa vazia a cada jogada.

**Fontes.** Chess Programming Wiki, *Time Management*.

---

## 5. Expert Iteration: a `net0`, a `net1` e a `net2` (4–9 nov)

**Porquê.** O MCTS sem rede dá o mesmo peso inicial às 3 jogadas e gasta iterações em jogadas obviamente más. Uma rede
pequena que aprendesse com as partidas do próprio MCTS podia dizer à procura por onde começar.

**Ideia.** Expert Iteration (Anthony, Tian & Barber 2017): a procura é o **perito**, a rede é o **aprendiz**. O MCTS joga
partidas; cada decisão dá um exemplo `(x, π, z)`: a posição vista pelo rider, a fração das visitas na raiz e o lugar
final. A rede aprende a imitar as visitas e passa a guiar a procura seguinte como probabilidades a priori, com a
seleção **PUCT** do AlphaZero:

```
PUCT(a) = Q(a) + c_puct · P(a) · √N / (1 + n(a))        c_puct = 1
```

Um filho por visitar usa o valor médio do pai (*first-play urgency*). Ao contrário do AlphaZero, **o valor das folhas
continua a ser o território**: a cabeça de valor da rede errou mais (0,084 contra 0,073 de erro quadrático no lugar
final).

**A rede.** Entrada: a janela 15×15 à volta da cabeça, **rodada** para a frente ficar sempre para cima, em 3 canais
(onde não se pode entrar, as cabeças dos outros, onde podem estar no turno seguinte), mais os riders vivos / 17.
Rodar a janela dá a invariância que a convolução daria: no piloto, CNNs até 64 canais × 4 camadas ficaram nos mesmos
74–76% de acerto da MLP. MLP 256–128 com uma cabeça de política (softmax) e uma de valor (sigmoide), 206 724
parâmetros. Segue o NNUE e não o AlphaZero: pequena e avaliada no CPU dentro da procura (~9 µs); a primeira camada só
soma as entradas não nulas (~3% da janela). Uma iteração passa de 152 µs para 174 µs (+14%).

**O treino.** Partidas de 17 riders em 128×128, 800 iterações por jogada (~8 000 exemplos por partida). Perda:
entropia cruzada da política contra π + erro quadrático do valor contra z, peso 1 cada. Adam 10⁻³, lotes de 1 024, 5
épocas, uma semente de partida em cada 10 fora do treino (a divisão é por partida: turnos seguidos são quase a mesma
posição). Os pesos são exportados para `.npz` e o forward reescrito em Numba: no jogo não há PyTorch.

**As gerações.** A `net0` aprendeu com as 65 partidas do piloto (MCTS sem rede); a `net1` juntou-lhes 100 partidas da
geração 1 (MCTS guiado pela `net0`); a `net2` juntou ainda 200 da geração 2. Junta-se tudo, para a rede não esquecer
posições que a nova procura deixou de visitar. Uma rede nova só substitui a melhor se ganhar em partidas nas mesmas
sementes.

**Resultados.**

- A `net0` acerta a jogada mais visitada em 75,3% das decisões de teste (a regra "primeira casa livre": 64,4%). Mais
  dados ainda ajudavam, cada vez menos, e foi isso que justificou o ciclo de gerações:

<!--FIG:net0-->

- Torneio interno, 64 partidas de 17 riders a 1 s:

<!--FIG:internal-->

- As gerações não se separaram: a porta da geração 1 e a `net2` contra a `net1` ficaram com o intervalo sobre o zero
  (−0,45 [−1,43; +0,55] e +0,40 [−0,06; +0,86]). A `net1` ficou por ser a primeira do ranking nos jogos completos.

**Experiências à volta do ciclo.**

- **Quanta procura no treino?** (`2026-11-08-training-budget`) A concordância dos alvos com o agente do torneio sobe de
  ~0,90 com 1 600 iterações para 0,946 com 12 800; cada partida fica proporcionalmente mais cara. Ficaram 800.
- **Que tabuleiros de treino?** (`2026-11-08-board-variants`) Em 64×64 há 3,3× os colapsos e 9,6× as armadilhas pelo
  mesmo cálculo; em 96×96, 1,6× e 2,2×.
- **Que receita para a geração 3?** (`2026-11-09-gen3-recipe`) Redes treinadas com receitas diferentes jogaram na mesma
  partida (68 partidas): nenhuma bateu a referência; dar procuras completas só a 40% das jogadas perdeu 0,81 lugares
  [0,01; 1,61]. Ficou a `net1`.

**Decisão.** A `net1` entra como prior. O ciclo parou de melhorar depois da geração 1. A explicação mais provável, não
medida: só os priors aprendem; o valor das folhas continua a ser o território, geração após geração.

**Fontes.** Anthony, Tian & Barber 2017; Silver et al. 2018 (PUCT, AlphaZero); Rosin 2011 (PUCT); Nasu 2018 (NNUE).

---

## 6. Onde perdemos: o detetor de erros e a verificação na raiz (8–10 nov)

**Porquê.** No 2.º dia do torneio (10 nov.), em 3 das 4 partidas fomos fechados pelo nosso próprio rasto, em regiões
de 2 827, 962 e 284 células. Queríamos saber onde estava o erro, e se havia fuga.

**Ideia** (`2026-11-08-mistake-finder`). Para cada fecho numa região com menos de 50 células, recuar 2, 4, 8, … até 256
turnos e testar se o rider ainda escapa, jogado 20 jogadas por um professor forte (o MCTS com 6 400 iterações, ou o
minimax paranoico). Uma fuga só conta como robusta se resistir com os 2 adversários mais próximos também a procurar,
em 3 sementes.

**Resultados.** De 668 fechos, 472 já estavam perdidos 256 turnos antes e 196 tinham fuga; 40 dessas fugas eram
robustas. O turno decisivo fica em mediana 25 turnos antes do fecho (de 1 a 201). Treinar a rede com estas 40 posições
não serviu: acertou as de treino e quase nenhuma de teste.

**Verificação na raiz** (`2026-11-10-root-veto`). Vetar, ou penalizar no prior, as jogadas que deixam menos de uma fração
do espaço da melhor alternativa: corrige 15–19 dos 40 erros, sem falsos alarmes, mas não chegou a partidas.

**Decisão.** Os erros caros decidem-se muito antes do fecho, longe do alcance da procura (5–10 jogadas) e muitas vezes
fora da janela 15×15. Corrigi-los posição a posição não generaliza: a rede tem de ver o que leva a eles. Daqui vêm as
secções 8 e 10.

---

## 7. O valor das folhas aprendido, a folha `life` e o c_puct (9–10 nov)

**Porquê.** A outra suspeita: a folha é o território de agora e nunca aprende.

**Valor aprendido** (`2026-11-10-leaf-value`). Uma rede pequena corrige o território calibrado a partir de 12 factos
(o território e as suas partes, as nossas células, as do maior adversário, vivos, se estamos isolados…) ou 22 (com as
bordas e os tampões: células únicas cujo enchimento corta a nossa região, pontos de articulação de Tarjan). 975 428
posições de 790 partidas; a correção começa em zero. Pequena porque cada rider dá um só resultado por partida
(~13 600 resultados independentes, não 975 mil).

| valor da folha | erro quadrático | ordem dos pares |
| --- | --- | --- |
| território calibrado | 0,0602 | 0,714 |
| + correção: básicos | 0,0489 | 0,722 |
| + correção: básicos + tampões | 0,0478 | 0,727 |

Prevê 21% melhor, mas não joga melhor: em partidas emparelhadas a 1 s, os básicos ganharam +0,15 [−0,85; +1,15] lugares
numa execução e perderam 1,81 [0,17; 3,44] noutra. Explicações possíveis, não medidas: a procura precisa de **ordenar** jogadas
irmãs, não de acertar no nível do valor; o valor aprendeu em posições reais e avalia posições imaginadas no fundo da
árvore; e a `net1` aprendeu a imitar uma procura avaliada pelo território. A experiência deixou também a procura ~1/3
mais rápida (território contado durante o enchimento, 1,6×; a camada da rede sem matriz temporária, 8,7 → 3,2 µs).

**Folha pelo tempo de vida** (`2026-11-10-life-leaf`, `MCTS_LEAF=life`). Cada rider vale o tempo que se espera que viva:
selado, o limite das cores da região; ainda em contacto, `0,5 · território + 100`; uma célula disputada vale metade de
uma selada. 48 partidas de 6 riders: sela 145 turnos mais cedo [58; 232], mas o lugar fica igual, −0,01 [−0,42; +0,41].
Fica como opção, desligada.

**c_puct** (`2026-11-10-puct`). 0,5 e 2,0 em vez de 1,0: −0,05 e −0,09, no ruído. Fica 1,0.

**Fontes.** Tarjan 1972 (pontos de articulação); Silver et al. 2018 (c_puct).

---

## 8. Ver mais longe: território futuro, janela maior, tabuleiro inteiro (8–12 nov)

**Porquê.** A secção 6 mostrou que os erros caros se decidem longe e cedo. No piloto, nas primeiras ~150 jogadas nem o
território nem a rede da janela previam o lugar final (correlação ≤ 0,14). Falta informação à janela?

**Tabuleiro inteiro em blocos 4×4** (7 nov.). O tabuleiro no referencial do rider, agrupado em blocos de 4×4 (3 planos
de 32×32), junto à janela da `net0`. Para o valor, quase duplicou a correlação com o lugar final a partir do turno 150
(0,36–0,38 contra 0,20 da janela), longe do território (0,60). Para a jogada não ajudou (74,6–74,9% contra
75,1–75,3%). Conclusão: o resto do tabuleiro tem informação, e os blocos 4×4 são uma forma barata de a dar.

**Prever o território com uma CNN** (`2026-11-08-territory-forecast`, `2026-11-10-root-cnn`). Uma CNN prevê quem fica
com cada célula daqui a 10, 30, 100 e 300 turnos. 11 planos de 128×128 por rider; convoluções dilatadas (1, 2, 4, …,
32) com padding circular (o tabuleiro é um toro) e resíduos, para cada saída ver o tabuleiro todo em 8 camadas; 32
canais, 97 018 parâmetros. A última camada começa a zero e soma-se ao log do território de agora: antes de treinar, a
rede *é* o território, e só aprende a correção. 103 364 posições de treino.

| medida | CNN | território |
| --- | --- | --- |
| ordenar os riders (15–17 vivos) | +0,013 [+0,011; +0,016] | 0 |
| ser fechado em 30 turnos (AUC) | 0,778 | 0,758 |
| ser fechado em 10 turnos (AUC) | 0,806 | 0,806 |

Prevê um pouco melhor, mas custava 1,7–2,1 s por posição (contra ~0,2 ms por folha) e à profundidade a que a procura
decide nunca mudou um veredicto do território. Nenhuma versão chegou a partidas.

**Uma janela exata maior?** (`2026-11-10-window-size`) A mesma rede com a janela cortada a 11, 15, 21 e 31, em 300
partidas: contra a 15, a 11 deu +1,3 [−1,3; +4,7] pontos, a 21 +0,7 [−1,3; +3,3] e a 31 −0,7 [−3,3; +2,0]. Mais células
exatas não ajudam: a 31 tem 4× mais pesos na primeira camada e acerta o mesmo. Ficou a 15.

**Rede de tabuleiro inteiro, estilo NNUE** (`2026-11-10-whole-board-net`). A primeira camada é uma soma de linhas de uma
tabela de 65 536 × 256 = 16,8 milhões de parâmetros, uma linha por célula ocupada; depois 256 → 32 → 32 e três cabeças,
uma delas a prever o destino das células livres (um sinal por célula, mais rico do que uma jogada por exemplo).
Exemplos espelhados esquerda/direita. Restrita ao raio 7, empata com a rede da janela: −0,023 [−0,084; +0,035] nas
posições difíceis.

**Balanço: a ideia da fóvea.** O resto do tabuleiro tem informação e os erros caros decidem-se longe; mas alargar a
janela exata não ajuda, o tabuleiro inteiro em resolução total é lento demais numa CNN e tem pesos demais numa MLP
(17 milhões para ~1 milhão de posições). Daí a fóvea: **exato perto, grosseiro longe** (secção 10).

**Fontes.** Yu & Koltun 2016 (convoluções dilatadas); He et al. 2016 (resíduos); Nasu 2018 (NNUE); Wu 2019 (KataGo,
cabeça auxiliar de posse).

---

## 9. O modelo dos adversários: uma tabela em vez da rede (12–14 nov)

**Porquê.** Até aqui os adversários simulados eram movidos pela `net1` (os que estavam a ≤ 7 células) ou ao acaso. Mas
a `net1` aprendeu com as visitas da **nossa** procura: prevê o que nós faríamos. Nas transcrições oficiais, as outras
equipas seguem em frente até perto das paredes: P(em frente) 0,78–0,82 a 2–4 células da parede, contra 0,19–0,21
nos nossos riders.

**Ideia** (`2026-11-12-opponent-model`). Uma tabela dá a probabilidade de um adversário seguir em frente, conforme três
coisas: a sua jogada anterior (seguiu em frente ou virou), quantas saídas livres tem (2 ou 3) e o escalão da distância
à parede em frente. Se a frente está bloqueada, vira ao acaso para uma saída livre; senão segue em frente com
probabilidade p e vira com o resto. Ajustada a 45 204 decisões das outras equipas nas partidas de 9–12 nov., antes de
cada rider ficar isolado.

**Contagem por adversário.** Durante a partida conta-se quantas vezes cada adversário seguiu em frente onde podia
virar, e a tabela desloca-se para ele em log-odds, com um prior de 20 decisões. Custa 2–5 ms por jogada.

**Resultados.**

| modelo dos adversários | log-verosimilhança por decisão (mais alto é melhor) |
| --- | --- |
| tabela P(em frente) | −0,33 |
| rede treinada nas nossas partidas | −0,65 |

- **Em partidas** (201 partidas de 17 riders, 800 iterações, só agentes nossos e `greedy_space`): mover todos os
  adversários por uma tabela (a das nossas partidas) ficou +1,13 [+0,61; +1,64] lugares à frente da rede a ≤ 7 células.
- **Nas partidas das outras equipas** (previsão): Markov −0,442; tabela −0,424; tabela + contagem −0,406.
- **Contagem contra tabela simples** em partidas (50, com os minimax da equipa): −0,01 [−1,33; +1,30], não se separam.

**Decisão.** O ganho em lugares veio de trocar a rede pela tabela. A tabela das outras equipas e a contagem escolheram-se
pela previsão; em partidas não se distinguem da tabela simples. A tabela custa quase nada na procura (o mesmo número de
iterações).

**Depois** (`2026-11-13-opponent-history`): mais história de cada adversário (retas seguidas, lado da última viragem,
paredes dos lados) prevê um pouco melhor; a arena parou sem leitura final. Ficou a tabela.

**Fontes.** Knegt, Drugan & Wiering 2018 (modelação de adversários no Tron); transcrições oficiais dos torneios
semanais.

---

## 10. A MLP foveada — `agents/mcts/fovea_root.py` (13–22 nov)

**Porquê.** A secção 8 deixou a ideia da fóvea. Faltava saber se uma rede com essa vista escolhia melhor.

**Como se mede uma rede antes das partidas.** Uma partida emparelhada custa minutos e o ruído pede centenas. Para
comparar dezenas de variantes de rede fez-se um **conjunto de referência** (`refset.py`): 600 posições de 40 partidas
que nenhuma rede viu, 2/3 difíceis (a `net1` não escolhe a jogada de uma procura forte) e 1/3 ao acaso. Duas metades:
a metade A escolhe a melhor versão de cada treino, a metade B só reporta. Na versão final, cada posição foi procurada
duas vezes com 51 200 iterações; uma jogada passa se o seu valor não está claramente abaixo do da melhor (z = 2 pela
diferença entre as duas procuras). Limitação: as procuras de referência usam a `net1`; servem para comparar redes entre
si, não para provar que uma é melhor do que a `net1` dentro da procura.

**A entrada.** A janela exata 15×15 da `net1`, o resto do tabuleiro em blocos 4×4 do raio 8 ao 64 (no toro de 128
nenhuma célula fica a mais de 64), e as 8 cabeças mais próximas (posição / 64, distância / 128): 1 755 entradas em vez
das 49 152 de 3 planos de 128×128.

**As hipóteses, por ordem.**

1. **A fóvea com os alvos de sempre** (visitas): nas difíceis acertou 0,397, exatamente o mesmo que só com a janela;
   com 3,4× mais partidas, igual. Mas a rede *usava* o tabuleiro distante: anulá-lo mudava 19–26% das jogadas. Usava-o
   tantas vezes mal como bem.
2. **Falta de capacidade?** MLP 1024–512–256: 0,385. CNN na janela 31×31: 0,408. Mais dados: igual. Não era capacidade.
3. **O alvo?** O alvo passou a ser o **valor** de cada jogada em vez das visitas: `softmax((q − max q) / τ)`, τ = 0,01,
   sobre as jogadas com 10 ou mais visitas. A rede só com a janela passou de 0,397 para 0,506 e a foveada para 0,557:
   +0,161 [+0,083; +0,236]. Anular a parte distante mudava agora 37% das jogadas e fazia-a descer para 0,431. A
   hipótese, não medida diretamente: as visitas misturam o que a jogada vale com o que a procura explorou por ter sido
   sugerido pela `net1`; o q diz só quanto vale.
4. **A forma da vista** (já com o alvo de valor): bandas de 2, 4, 8 células 0,448; blocos 4×4 0,557; blocos 2×2 0,546
   (4× mais entradas, sem ganho). Glimpses exatos 7×7 à volta das 4 cabeças mais próximas: sem ganho. Crescer a vista
   anel a anel como currículo: 0,593 e 0,580, contra 0,642 da forma fixa. 16 cabeças contra 8: 0,655 contra 0,661.

<!--FIG:fovea-->

**A deriva.** Na procura, a rede corre também nos nós abaixo da raiz, e calcular o tabuleiro distante em cada nó seria
caro: esses nós usam o da raiz, umas jogadas atrasado. No treino imita-se isso: o tabuleiro distante de cada exemplo é
tirado de uma posição sorteada entre 0 e 10 jogadas antes (0,660 nas decisivas, no ruído de 0,685 sem deriva). Na
procura, a soma da primeira camada para a parte distante é calculada uma vez na raiz, e em cada nó só se somam os
blocos que mudaram e a janela (a mesma ideia do NNUE).

**O treino.** A MLP 256–128 da `net1`, 482 819 parâmetros. 808 252 exemplos de 100 partidas; Adam 10⁻³, lotes de
1 024. Depois de cada meia passagem pelos dados a rede é pontuada na metade A e guarda-se a melhor de 60 versões: o pico
vem ao fim de ~3 passagens, e depois piora. A paragem antecipada é a única regularização (sem dropout nem decaimento
de pesos); uma corrida de 90 passagens acertava 0,833 nas posições difíceis de treino e 0,464 nas de validação.

**Resultados.** Na medida mais fina do conjunto de referência, a `net1` acerta 0,610 das posições difíceis e a foveada
0,775: +0,165 [+0,12; +0,21]. Em partidas, a MLP na raiz ganhou +0,49 [+0,09; +0,88] lugares sobre `main` em 480
partidas a 800 iterações. Entrou no agente na secção 14.

**Fontes.** `experiments/2026-11-13-foveated-mlp`; Prechelt 1998 (paragem antecipada).

---

## 11. AlphaZero em 32×32 — `experiments/2026-11-14-alphazero` (14–16 nov)

**Porquê.** A ideia oposta à fóvea: em vez de darmos à rede o território e a vista que achamos importantes, ela
aprenderia tudo sozinha, só por self-play. O plano era crescer por fases: 32×32 com 4 riders, depois 64×64, depois
128×128 com 16.

**Ideia.** Uma CNN multi-escala (a pirâmide desce até 1×1 com os mesmos blocos em cada escala, por isso os pesos não
dependem do tamanho do tabuleiro), 64 canais, 329 mil parâmetros, GroupNorm. Escolhida entre três arquiteturas pela
correlação do valor com o lugar final: residual 0,34, multi-escala 32 canais 0,35, 64 canais 0,39.

- **Self-play:** 128 partidas em paralelo por GPU; 75% das jogadas com procuras rápidas de 32 simulações e 25% com
  procuras completas de 192, e só as completas treinam a política (o truque do KataGo). Ruído de Dirichlet (α = 4) na
  raiz.
- **Perda:** política + valor + 0,5 × a posse de cada célula (cabeça auxiliar, como no KataGo).
- **Treino:** AdamW 10⁻³, decaimento 10⁻⁴, lotes de 256, uma janela com as últimas 20 000 partidas; uma versão nova a
  cada 500 passos; a cada 20 versões, a mais nova joga 80 partidas contra a melhor.

**Resultados.** A v40 do run 6 ficou −0,65 [−1,05; −0,23] lugares à frente da melhor do run anterior. Contra o MCTS de
então a 800 iterações: igual em 32×32 (+0,006 [−0,24; +0,24], 80 partidas), 0,71 lugares atrás em 64×64
(+0,71 [+0,28; +1,09], 40 partidas). As versões treinadas quase só em 64×64 pioraram em 32×32.

**Decisão.** Parado: chegar ao 128×128 com 16 riders exigia dias de computação antes da primeira resposta.

**Fontes.** Silver et al. 2018 (AlphaZero); Wu 2019 (KataGo: procuras rápidas e completas, cabeça de posse).

---

## 12. O aluno — `agents/mcts/student.py` (17–20 nov)

**Porquê.** A segunda tentativa de substituir o território nas folhas, juntando as ideias anteriores.

**Ideia** (`2026-11-17-student`). O corpo da MLP foveada, com os 12 factos da secção 7 à entrada e três saídas de valor:
o nosso lugar daqui a 100 turnos, daqui a 300 e no fim. Os horizontes curtos são alvos menos ruidosos e ajudam o corpo
a aprender. Adam 10⁻³, lotes de 1 024, 4 épocas de 1,5 milhões de amostras.

**Resultados.** Prevê o lugar final melhor do que o território (0,0737 contra 0,0785 de erro), mas nenhuma versão ganhou
ao MCTS de `main`: a melhor ganhou +0,14 [−1,34; +1,62] lugares em 12 partidas e perdeu 1,42 [0,71; 2,12] em 72. A
procura fazia ~0,7× as iterações.

**Decisão.** Desligado. Segunda vez que prever melhor fora do jogo não chega para jogar melhor (a primeira foi a
secção 7).

---

## 13. O espaço que não guardamos — `experiments/2026-11-17-kept-space` (17–22 nov)

**Porquê.** Nas 28 partidas da equipa docente (9–17 nov.), chegávamos ao turno 200 com o maior território mediano de
todas as equipas (1 192 células), mas isolávamo-nos numa região de 635: guardávamos ~0,56 do território do turno 200.
A equipa mais forte guardava ~0,93. A procura dava o território disputado como seguro.

<!--FIG:kept-->

**Ideias**, todas desligadas por omissão (a procura fica exatamente a mesma):

- **Adversários hostis** (`MCTS_HOSTILE=k:q`): os k adversários mais próximos trocam, com probabilidade q, a jogada da
  tabela pela que mais lhes aproxima a cabeça da nossa.
- **Rollout** (`MCTS_ROLLOUT=d`): antes de avaliar a folha, jogar mais d passos com uma política simples que não entra
  em becos.
- **Folha `life`** (secção 7), no campo da altura.

**Resultados** (lugares ganhos ao agente de então). `life` +0,13 [−0,70; +0,93], hostil −0,50 [−1,33; +0,30], rollout
de 8 passos −1,59 [−2,31; −0,89] (pior, com confiança). Hipótese para o rollout, não medida: cada iteração fica ~10% mais cara, e a política simples estraga o
território da folha mais do que o informa.

**Decisão.** Nenhuma entra. O problema ficou identificado mas por resolver (ver secção 23).

---

## 14. A MLP na raiz e a árvore partilhada — `agents/mcts/sharp.py` (20–23 nov)

**Porquê.** A MLP foveada ganhava no conjunto de referência e na raiz a 800 iterações. Faltava saber quanto confiar
nela, onde a usar, e como aproveitar os 8 núcleos do computador do torneio.

**A mistura na raiz** (`2026-11-20-root-prior`, `fovea_root.blend`). Um número k decide como se juntam a `net1` e a
MLP: com k ≤ 1 é uma média geométrica pesada (k = 0 só `net1`, k = 1 só MLP); com k > 1 a `net1` sai e a MLP é elevada
a k, o que a torna mais confiante. O k depende do turno (deduzido do número de células ocupadas, porque `play()` não o
recebe): 1,5 até ao turno 100, a descer linearmente até 0,5 no turno 400. Na abertura confiamos mais na MLP, que vê o
tabuleiro inteiro; mais tarde a procura vê o suficiente sozinha.

<!--FIG:k-->

**Abaixo da raiz.** Com a deriva (secção 10), a MLP dá os priors em todos os nós abaixo da raiz, no lugar da `net1`.

**Uma árvore partilhada pelos 8 núcleos** (`nb_shared_search_net`). Duas formas de usar os núcleos:

| | 8 árvores separadas | 1 árvore partilhada |
| --- | --- | --- |
| como | cada núcleo procura a sua árvore; somam-se as visitas das raízes | todos os núcleos leem e escrevem os mesmos nós |
| profundidade (jogadas nossas) | 8,1 | 12,2 |
| rapidez | referência | ~7% mais lenta por iteração |
| nas partidas | referência | −0,10 [−0,99; +0,80], 9 partidas: empate |

<!--FIG:shared-->

Sem trancas: cada escrita partilhada é uma instrução atómica (`atomic_add` reserva um nó, `atomic_cas` só o liga ao pai
se o lugar estiver vazio). O Numba não as tem; estão em `tron/optimized/_jit.py` como intrinsics que emitem as
instruções LLVM `atomicrmw` e `cmpxchg`. **Perda virtual:** a visita soma-se na descida e o valor só na subida, por
isso um nó com um worker lá dentro parece visitado e perdido, e os outros workers vão por outros ramos.

**Resultados** (partidas emparelhadas a 1 s, uma árvore num núcleo por lugar; **lugares ganhos**, positivo é melhor):

| série | partidas | resultado |
| --- | --- | --- |
| MLP na raiz contra só a `net1` | 72 | k 0,5: +0,87 [+0,13; +1,61]; k 1: +0,84 [+0,02; +1,66]; k 2: −0,62 [−1,42; +0,17] |
| k de 1,5 a 0,5 contra k fixo 0,5 | 130 | +0,84 [+0,26; +1,42]; os outros horários no ruído |
| k aprendido contra k 0,5 | 58 | −0,53 [−1,35; +0,30] |
| k 1,5 → 0,5 contra `main`, 8 árvores | 3 | +1,04 [−1,56; +3,65]; ganhou as 3 |

**Decisão.** É o agente submetido desde 22–23 nov. Duas ressalvas: não se mostrou que a `net1` ajuda no fim (k 0,5 e
k 1 deram o mesmo), e a forma da rampa (turnos 100 e 400) não foi varrida. A árvore partilhada entrou pela
profundidade (50% mais funda a troco de ~7% de velocidade), não por ter ganho lugares: 9 partidas não a separam.

**Fontes.** Chaslot, Winands & van den Herik 2008 (MCTS paralelo, perda virtual); Silver et al. 2018.

---

## 15. O release selado — `tron/release.py` (25 nov)

**Porquê.** A compilação a frio da procura demora ~77 s e o torneio só espera 30 s pelo processo do agente. O código
compilado era identificado por um hash de `tron/`, `agents/` e `experiments/` inteiros: um merge de 24 nov. que não
reconstruiu a cache deixou-nos fora de todas as partidas de 25 nov. (`worker did not respond within 30.000s`).

**Ideia.** O `play.py` da raiz só importa `submission/`, uma cópia selada. `python -m tron.release agents.mcts.sharp:play`
faz quatro passos: **trace** (joga o agente e anota os módulos e ficheiros que abre), **copy** (copia só esses, com os
imports reescritos), **build** (compila a cache para cada versão do Numba que o Nix do torneio pode instalar: 0.61,
0.63, 0.67, e a nossa, 0.68) e **verify** (a cópia tem de jogar exatamente as mesmas jogadas, e um import numa pasta
nova não pode compilar nada).

**Resultado.** O primeiro import carrega em ~0,5–1 s. Nada que se junte a `main` muda o que joga no torneio até ao
próximo release. Não voltámos a perder um dia por compilação.

---

## 16. A margem e a direção dos adversários (24–25 nov)

**Porquê.** O agente fechava-se cedo. A teoria: os adversários simulados pela tabela são mais fracos do que os reais;
nas linhas da procura "falham" a jogada que nos cortaria, e a folha conta-nos células que um adversário real tomaria.

**A margem** (`2026-11-24-margin-calibration`). Medido em 5 416 posições das 52 partidas oficiais em que jogámos: os
adversários da tabela ficam ~0,45 passos por turno simulado atrás dos reais, muito mais no fim do jogo. A correção:
na folha, contar cada adversário alguns passos mais perto de cada célula. A melhor versão (0,45 passos por turno, 48
partidas) ganhou +0,47 [−0,28; +1,22] lugares ao `sharp`, no ruído; a regra de paragem fixada antes terminou a linha.

**Para que lado viram?** (`2026-11-24-opponent-direction`) Factos baratos acrescentam +0,0025 nats por decisão à
previsão; com a reta que o adversário já leva, +0,03. Sem ganho que justificasse a mudança.

**Decisão.** Nenhuma entra.

---

## 17. O campo realista — `experiments/2026-12-01-realistic-field` (1–3 dez)

**Porquê.** Até 1 dez. testávamos cada variante contra campos feitos dos nossos agentes (cópias do MCTS submetido,
variantes, minimax da equipa). No mesmo dia, o agente submetido acabou em 6,96 ± 0,94 numa ronda e 8,81 ± 1,23 na
seguinte, só porque os lugares à volta mudaram: numa partida os lugares somam sempre o mesmo. E um dia de torneio (8
partidas, desvio-padrão de 4,3 lugares) tem um intervalo de ±3,0: não distingue duas versões.

**Ideia.** Um campo com **um lugar em teste e 15 lugares que imitam as 15 outras equipas**, construídos a partir das
transcrições oficiais (21 nov.–1 dez.), calibrado até o agente submetido ficar onde fica no torneio.

**Resultado.** É mais fácil do que o torneio (5,79 ± 0,56 contra 6,8–7,0), mas ordena as variantes. Todas as medidas
seguintes (secções 18–20) foram feitas nele.

---

## 18. Reconhecer quem joga como o `voronoi_greedy` — `experiments/2026-12-01-exploit` (1–2 dez)

**Porquê.** Algumas equipas jogavam de forma parecida com um baseline conhecido. Se as reconhecêssemos, a procura
podia simulá-las com o próprio baseline em vez da tabela.

**Ideia** (`sharp_exploit`). Prever cada adversário pelas cópias das outras equipas e pelo `voronoi_greedy`, e usar a
melhor de duas misturas por rider.

**Resultados.** Prevê melhor (+0,156), mas joga **+0,92 ± 1,22 lugares pior** (58 pares). E no torneio de 2 dez. a versão
que corria as cópias em PyTorch excedeu o tempo 32 vezes (os threads do PyTorch disputavam os 8 núcleos com a procura):
acabámos o dia em 11,6 de lugar médio.

**Decisão.** Retirada no dia seguinte (revert em `main`). Desde então, cada release passa um teste com um núcleo ocupado
por outro processo.

---

## 19. Voltar a medir no campo realista; pesos das células (2–3 dez)

**Reverificação** (`2026-12-02-field-reverification`). Três variantes julgadas antes em campos de cópias, agora no campo
realista contra o `sharp` (negativo = a variante à frente):

| variante | pares | Δ lugar |
| --- | --- | --- |
| peso do lugar 0,75 na folha (no `sharp`: 0,5) | 41 | +0,59 ± 1,66 |
| MLP da raiz afinada em 717 posições de erros e armadilhas | 68 | −0,33 ± 1,21 |
| folha `life` | 18 | +0,97 ± 2,43 |

Nenhuma exclui o zero; as três foram paradas.

**Pesos das células** (`2026-12-02-cell-weights`). Em vez de cada célula de Voronoi valer 1, aprender por jogo quanto
vale uma célula disputada e quanto a distância a desconta (4 parâmetros), a jogar no tamanho real com exploração. Em 79
pares não se detetou efeito (teste de declive p = 0,853). Parado.

---

## 20. A média de 20 MLPs na raiz — `experiments/2026-12-03-root-seeds` (3–4 dez)

**Porquê.** A MLP da raiz é uma rede treinada com uma semente. Redes treinadas da mesma forma com outras sementes erram
em posições diferentes.

**Ideia.** A raiz usa a **média das probabilidades de 20 redes irmãs**: a submetida e 19 treinadas exatamente como ela,
só com as sementes 1 a 19 (pesos iniciais e ordem dos exemplos). Abaixo da raiz fica uma só rede: 20 em cada nó
custariam 20× mais por nó. Na raiz custam ~4 ms por jogada.

**Como se mediu.** No campo realista, cada semente de partida jogada duas vezes (o submetido e a variante no mesmo
lugar, com os mesmos adversários). Os lugares decidem; os turnos sobrevividos são a verificação mais sensível.

| comparação | pares | Δ lugar | melhor / pior / igual | turnos sobrevividos |
| --- | --- | --- | --- | --- |
| **20 sementes na raiz contra o submetido** | **163** | **−0,89 ± 0,72** | 90 / 61 / 12 | **+114 ± 93** |
| 20 na raiz + uma rede destilada delas abaixo da raiz, contra o submetido | 50 | +0,34 ± 1,32 | 22 / 20 / 8 | −4 ± 164 |
| a mesma, contra as 20 só na raiz | 50 | +1,64 ± 1,28 | 18 / 29 / 3 | −200 ± 176 |

- **A rede destilada piorou.** Copiava a média das 20 em 94% das decisões (a submetida, 91%), mas posta abaixo da raiz
  perdeu o ganho todo.
- **O conjunto de referência não o previa:** nas 162 posições decisivas a média acerta só +0,025 do que uma rede, no
  ruído. Só as partidas mostraram o ganho.
- **O lugar de partida não explica o resultado** (teste de permutação p = 0,63). As duas partidas da mesma semente quase
  não se correlacionam (r = +0,09): o resultado decide-se durante a partida, e por isso são precisos ~160 pares para ver
  0,9 lugares.

**Tempo.** O `play.py` lançado, 8 núcleos, 2 968 jogadas de 16 riders: nenhum incidente, jogada mais longa 1,451 s
(limite 1,5 s), `import play` 0,65 s.

**Decisão.** É a versão submetida (release de 4 dez.). A 6 dez. congelámos o agente.

**Fontes.** Lakshminarayanan, Pritzel & Blundell 2017 (ensembles de redes com sementes diferentes); Hinton, Vinyals &
Dean 2015 (destilação).

---

## 21. O MCTS contra os minimax da equipa

Para justificar a escolha do MCTS como agente submetido (os minimax estão no documento do Manuel):

| experiência | montagem | resultado |
| --- | --- | --- |
| `2026-11-10-mm-vs-mcts-sizes` | 6 motas em 32², 48² e 64², 180 jogos, um núcleo por lugar | lugar médio: MCTS com `net1` 3,19 [2,94; 3,44], `mm_ordering` 3,40, `mm_fill` 3,72, MCTS sem rede 3,91 |
| `2026-11-25-mm-vs-mcts-16` | 16 motas em 128²: 12 MCTS submetidos e 4 minimax, 10 jogos a 1 s | o MCTS ganhou os 10. Diferença de lugar para o MCTS (negativo = o minimax atrás): `mm_brs` −1,09 [−3,41; +1,41], `mm_maxn` −1,79, `mm_mpmix` −4,29, `mm_offensive` −7,04; os melhores minimax não se separam do MCTS em 10 jogos |
| `2026-12-02-mm-fair-vs-mcts` | 8 MCTS e 8 `mm_brs_fair`, 4 jogos a 1,5 s | o minimax 2,69 lugares atrás [1,31; 3,88] |

A leitura: com 16 motas, o minimax tem de reduzir o jogo a 2 jogadores ou a um pior caso e chega a 2–3 rondas; o MCTS
amostra os adversários por um modelo do que eles fazem de facto e chega a ~12 jogadas nossas de profundidade. Sem rede,
o MCTS ficava atrás dos minimax; foram a rede e o modelo dos adversários que o puseram à frente.

---

## 22. O torneio

| data | resultado |
| --- | --- |
| 9 nov | 1.º de 6 |
| 10 nov | 5.º de 8 (lugar médio 4,13) |
| 16 nov | 1.º de 15 (lugar médio 3,75) |
| 17 nov | 8.º de 14 (6,75) |
| 21 nov a 1 dez | lugar médio 6,8–7,0 entre 16 equipas |
| 25 nov | fora: cache do Numba em falta (secção 15) |
| 2 dez | 11,6: 32 tempos excedidos da versão com PyTorch, retirada no dia seguinte (secção 18) |

---

## 23. O que aprendemos e o que ficou por fazer

**O que estas experiências ensinam.**

- **Prever melhor fora do jogo não é jogar melhor.** O valor das folhas aprendido (21% menos erro), a CNN do território,
  o aluno e a rede destilada foram todos melhores nas medidas fora do jogo, e nenhum ganhou partidas. Ao contrário, a
  média das 20 sementes ganhou partidas sem se distinguir no conjunto de referência. Por isso só as partidas
  emparelhadas decidem o que entra; as medidas fora do jogo servem para escolher o que vale a pena levar às partidas.
- **O alvo importou mais do que o tamanho.** Redes maiores, convolucionais e de tabuleiro inteiro nunca passaram a MLP
  256–128. O salto da foveada veio de trocar as visitas pelo valor de cada jogada.
- **Um modelo simples dos adversários ganhou a uma rede.** A rede previa-nos a nós; a tabela das outras equipas custa
  quase nada e deu +1,13 lugares.
- **O campo de teste muda o resultado.** Cópias nossas nos outros lugares enganavam (6,96 contra 8,81 no mesmo dia).
- **O tempo conta tanto como a força.** Os dois piores dias (25 nov. e 2 dez.) foram falhas de engenharia, não de
  estratégia.

**O problema que ficou.** Guardamos ~0,56 do território que tínhamos no turno 200; a equipa mais forte guarda ~0,93.
Nenhuma das correções testadas (folha `life`, adversários hostis, rollout, margem, pesos das células) passou.

**Trabalho futuro** (`2026-12-04-future-work`). Dois planos ficaram parados por exigirem dias de computação antes da
primeira resposta:

1. **Dados melhores para a MLP da raiz.** Em 70% das decisões a diferença de valor entre as duas melhores jogadas é menor
   do que 0,03: aí a procura de 800 iterações escolhe quase ao acaso, e a rede aprende ruído. Nas decisões claras a rede
   acerta 0,882, e sobe com mais partidas (100: 0,772–0,823; 340: 0,842–0,871; 1 180: 0,871–0,891).
2. **AlphaZero em 128×128** com 16 riders, continuando a secção 11.

---

# Fontes

| fonte | secções |
| --- | --- |
| Enunciado do projeto 2 (`project2.pdf`), §7.3 | 1 |
| C. B. Browne et al., "A Survey of Monte Carlo Tree Search Methods", *IEEE TCIAIG* 4(1), 2012 | 1 |
| L. Kocsis & C. Szepesvári, "Bandit Based Monte-Carlo Planning", ECML 2006 | 1 |
| S. K. Lam, A. Pitrou & S. Seibert, "Numba: A LLVM-based Python JIT Compiler", LLVM-HPC 2015 | 2, 14 |
| a1k0n, *Google AI Challenge post-mortem*, 2010 | 3 |
| Chess Programming Wiki, *Time Management* | 4 |
| T. Anthony, Z. Tian & D. Barber, "Thinking Fast and Slow with Deep Learning and Tree Search", NeurIPS 2017 | 5 |
| D. Silver et al., "A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play", *Science* 362, 2018 | 5, 7, 11, 14 |
| C. D. Rosin, "Multi-armed bandits with episode context", *Ann. Math. Artif. Intell.* 61(3), 2011 | 5 |
| Y. Nasu, "Efficiently Updatable Neural-Network-based Evaluation Functions for Computer Shogi", 2018 | 5, 8, 10 |
| R. E. Tarjan, "Depth-First Search and Linear Graph Algorithms", *SIAM J. Comput.* 1(2), 1972 | 7 |
| F. Yu & V. Koltun, "Multi-Scale Context Aggregation by Dilated Convolutions", ICLR 2016 | 8 |
| K. He, X. Zhang, S. Ren & J. Sun, "Deep Residual Learning for Image Recognition", CVPR 2016 | 8 |
| D. J. Wu, "Accelerating Self-Play Learning in Go" (KataGo), 2019 | 8, 11 |
| S. Knegt, M. Drugan & M. Wiering, "Opponent Modelling in the Game of Tron using Reinforcement Learning", ICAART 2018 | 9 |
| L. Prechelt, "Early Stopping — But When?", em *Neural Networks: Tricks of the Trade*, 1998 | 10 |
| G. Chaslot, M. Winands & H. J. van den Herik, "Parallel Monte-Carlo Tree Search", CG 2008 | 14 |
| B. Lakshminarayanan, A. Pritzel & C. Blundell, "Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles", NeurIPS 2017 | 20 |
| G. Hinton, O. Vinyals & J. Dean, "Distilling the Knowledge in a Neural Network", 2015 | 20 |

Fontes do próprio repositório: `agents/mcts/README.md`, o código em `agents/mcts/` e `tron/optimized/`, e a pasta de
cada experiência citada em cada secção (`experiments/README.md` tem a tabela de todas).
