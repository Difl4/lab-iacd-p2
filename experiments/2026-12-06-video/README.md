# Vídeo: do MCTS ao agente submetido (a parte do Tiago, ~70 s)

O guião da parte sobre a evolução do agente. Os clipes são de partidas oficiais reais, cada um com a peça do agente
que esse passo acrescentou desenhada sobre o tabuleiro e, ao lado, as probabilidades de jogada dessa peça. A partida
principal é a n.º 3 de 5 Dez (16 equipas, 2.º lugar), jogada pelo agente submetido; o solver vem da n.º 5 de 30 Nov
(1.º lugar), onde ficámos isolados cedo com 1309 células.

## Guião

| clipe | s | o que se vê | o que se diz |
|---|---|---|---|
| `1_intro` | 6 | a partida a correr, o nosso rider a dourado | "O nosso agente é uma procura MCTS que foi ganhando peças. Vou mostrar o que cada uma vê." |
| `2_territorio` | 7 | a verde, o território que a folha conta | "A procura simula jogadas e, em cada folha, conta o território: as células a que chegamos primeiro." |
| `3_solver` | 7 | outra partida: isolados, a região que o solver enche | "Como o Duarte mostrou, quando ficamos isolados o solver enche a região até ao fim." |
| `4_net1` | 11 | a janela 15×15; as probabilidades da net1 | "Depois, uma rede treinada nas próprias procuras, a net1, diz à procura por onde começar. Mas só vê esta janela." |
| `5_adversarios` | 7 | os adversários marcados; 1,13 lugares | "Dentro da procura, os adversários seguem uma tabela do que os riders realmente fazem, e não a nossa rede: mais 1,13 lugares." |
| `6_mlp` | 13 | janela, blocos 4×4, 8 cabeças; as probabilidades da MLP | "Uma segunda rede vê o tabuleiro inteiro: perto em detalhe, longe em blocos. Guia a procura: na raiz, misturada com a net1, e sozinha em todos os outros nós da árvore." |
| `7_sementes` | 13 | as 20 MLPs (um ponto cada), a média e a raiz; 0,89 lugares | "Por fim, a média de 20 redes iguais, só com sementes diferentes. Onde discordam, a média decide. Ganhou 0,89 lugares: é o agente que submetemos." |
| `8_final` | 6 | o fim da partida: 2.º lugar | (pausa) |

Cerca de 150 palavras em 70 s.
