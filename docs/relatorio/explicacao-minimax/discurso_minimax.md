# Discurso — o agente minimax (~4 min)

~540 palavras. Os tempos são indicativos, a ~135 palavras por minuto (4:00); a 140 fica em ~3:50. Se estiver a
ir devagar, a frase em *itálico* (~10 s) pode cair.

---

**[0:00 – 0:20] Porquê o minimax**

O Tron é um jogo de informação perfeita e sem sorte, o tipo de jogo para que o minimax foi feito. E o vencedor do
Google AI Challenge de 2010, que era o Tron, usou minimax. Começámos aí, e cada versão corrigiu um defeito da
anterior.

**[0:20 – 1:05] A base**

O minimax simula o futuro como uma árvore: escolho a melhor jogada para mim, assumindo que o adversário responde com
a pior. A uma certa profundidade paramos e avaliamos pelo **território**: as células a que chego primeiro. A **poda
alfa-beta** evita avaliar ramos que não mudam a decisão; o **aprofundamento iterativo** vai uma ronda mais fundo de
cada vez, até acabar o tempo; e a **ordenação** tenta primeiro a melhor jogada da ronda anterior, para cortar mais.
Também castigamos mais as derrotas mais cedo: como a procura é pessimista, muitas "derrotas certas" nem são reais, e
aguentar dá ao adversário tempo para errar.

**[1:05 – 2:10] Vários adversários**

Mas o minimax é para dois jogadores, e no torneio somos até dezasseis. O **paranoico** junta os adversários numa
equipa contra mim, mas com k adversários são 3 elevado a k respostas por ronda: só cabiam os dois mais próximos.

O **Best-Reply Search** deixa responder só o adversário mais perigoso; os outros jogam uma jogada por defeito, tirada
de uma **tabela** com os hábitos das outras equipas. Passam a ser 3 vezes k respostas, e todos os adversários entram
na procura.

Testámos ainda o **max-n**, em que cada um maximiza o seu próprio território, mais realista mas sem poda alfa-beta; *a estratégia **ofensiva** e o
**MP-Mix**, que alterna entre defender e atacar;* e uma **matriz de jogadas simultâneas**, porque no Tron ninguém conhece
a jogada do outro antes de jogar: como no par-ou-ímpar, escolhemos uma mistura de jogadas, por equilíbrio de Nash.

**[2:10 – 2:30] Velocidade**

Para ver mais fundo, compilámos a procura em **Numba**, jogamos e desfazemos as jogadas no mesmo tabuleiro em vez de
o copiar, e usamos **vários núcleos**. Quando ficamos isolados, um algoritmo de **enchimento** escolhe a jogada que
deixa mais células utilizáveis.

**[2:30 – 3:00] Avaliação feita à mão**

Ao analisar as derrotas, vimos que os minimax quase nunca chocam: fecham-se do lado mais pequeno quando o tabuleiro
se parte. Atacámos então a avaliação, primeiro à mão: partir o território em **câmaras** nos pontos de corte, para
ver que o espaço do outro lado de um gargalo pode não ser nosso; e premiar manter a fronteira até termos a nossa **parte justa** do tabuleiro.

**[3:00 – 3:45] Redes neuronais**

Depois, em vez de adivinhar a avaliação, aprendê-la. Uma **rede de valor nas folhas** corrige o território e prevê o
lugar final. Treinámo-la primeiro de forma **supervisionada**, com cerca de 1700 jogos do minimax, e depois por
**reforço**: no **RootStrap** a rede aprende o valor que a própria procura lhe dá, e na **Expert Iteration** a
procura com a rede ensina a rede seguinte.

Uma segunda rede modela os **adversários**: olha para uma janela de 15 por 15 à volta de cada um e prevê a sua
jogada, em vez da jogada por defeito do Best-Reply Search. Foi treinada com os nossos jogos e com os das outras
equipas.

**[3:45 – 4:00] Fecho**

Em resumo: partimos do minimax de manual e adaptámo-lo a muitos jogadores, a jogadas simultâneas e a um segundo por
jogada, até ter redes neuronais dentro da procura. Os resultados vêm a seguir.
