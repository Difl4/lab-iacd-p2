# mm_offensive

O `mm_maxn` com a **estratégia ofensiva dirigida**: nas nossas jogadas escolhemos o que é pior para um adversário
alvo, não o que é melhor para nós. É o oposto do paranoico, onde nós nos protegemos e os adversários nos atacam.

**A estratégia** (Zuckerman, Felner & Kraus 2009, §2, pág. 2, Figura 1). O jogador da raiz escolhe primeiro um
adversário alvo. Depois, nos seus níveis da árvore, escolhe o filho com o valor mais baixo para o alvo. Nos níveis
dos adversários, cada um maximiza o seu próprio valor, como no max-n. Os autores dizem que é o complemento ofensivo
do paranoico, e que o paranoico só é razoável se houver razões para crer que os outros nos querem atacar.

**O alvo é o líder**, como no MP-Mix (§3, Algoritmo 1): o membro da equipa com mais território na raiz.

**Diferenças em relação ao artigo:**

- **Atacamos sempre.** O MP-Mix só ataca quando o líder vai à frente do 2.º por mais do que um limiar `To`, e
  noutros casos joga max-n ou paranoico. Aqui não há limiares nem trocas.
- **O líder é escolhido só entre a equipa** (os 2 adversários mais próximos, que são os que a procura vê), não entre
  todos os jogadores.
- **Os empates** entre jogadas igualmente más para o alvo vão para a melhor para nós. O artigo não diz como desempata.

**O que o artigo encontrou.** O ofensivo sempre ligado (o jogador OMIX, `To = 20`, `Td = ∞`) foi o pior jogador no
Hearts contra 3 max-n: 16% dos torneios ganhos, contra ~23% do max-n e 32% do MP-Mix (§4.1, Experiência 3, Figura 3,
pág. 4). A explicação deles: ao atacar o líder enfraquece-se, e os outros avançam mais depressa. Os autores escrevem
que o ofensivo não é razoável sozinho, e só o usaram dentro do MP-Mix (§4, pág. 3). Também mostram que o MP-Mix
ganha mais quando é fácil prejudicar os outros: muito mais no Risk do que no Hearts (§5, "Opponent Impact"). Se o
Tron se parece mais com o Risk, é uma das coisas que esta experiência pode mostrar.

**A nossa morte vem primeiro (correção de 24 nov.).** Na primeira versão a nossa vida não entrava na escolha, e 88%
dos riders do `mm_offensive` morreram a bater num rasto, em último (`experiments/2026-11-23-mm-deaths`). Repetindo 25
dessas mortes a partir das jogadas guardadas, a versão antiga volta a escolher a jogada fatal nas 25, sempre a 2
rondas de profundidade e nunca a 1. A razão: um ramo em que morremos acaba logo, e o território do alvo lê-se aí ao
fim de 1 ronda; nos ramos em que vivemos lê-se ao fim de 2, depois de o alvo ter crescido. A morte parecia o melhor
ataque por diferenças de ~10–40 células. Agora, nos nossos níveis, uma jogada ordena-se por:

1. vivos antes de mortos;
2. entre mortes, a mais tardia;
3. o valor mais baixo para o alvo;
4. o melhor para nós.

Quando todos morrem na mesma ronda, o nosso valor passa a ser uma morte (o `mm_maxn` dava 0 a todos, abaixo de
qualquer território); o da equipa fica 0, como o max-n dela o vê no `mm_maxn`. Na raiz, uma jogada contra um rasto
nunca se joga se houver uma célula livre ao lado. Nas mesmas 25 posições, a versão corrigida não escolhe a jogada
fatal em nenhuma. O artigo não trata disto: no Hearts e no Risk ninguém morre a meio do jogo.

O resto é o `mm_maxn`: os adversários em max-n com empates contra nós, valores de território, os outros riders pela
tabela P(seguir em frente), sem alfa-beta, aprofundamento iterativo, enchimento quando fica isolado, relógio adaptável.

**Fontes.** I. Zuckerman, A. Felner, S. Kraus, "Mixing Search Strategies for Multi-Player Games", IJCAI 2009,
págs. 646–652 (`Referencias Agentes Tron/artigos/Zuckerman-Felner-Kraus_2009_MP-Mix.pdf`); as do `mm_maxn`.

**Verificação** (`tests/test_mm_offensive.py`): o alvo é o membro com mais território; escolhe a jogada pior para o
alvo mesmo que seja pior para nós; nos empates fica com a melhor para nós; a nossa morte é pior do que qualquer
ataque; entre mortes, a mais tardia; morrerem todos juntos conta como a nossa morte; nunca contra um rasto havendo
célula livre; joga sempre uma jogada válida.
