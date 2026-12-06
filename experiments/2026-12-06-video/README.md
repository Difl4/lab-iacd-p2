# Vídeo: do MCTS ao agente submetido (a parte do Tiago, ~70 s)

Clipes de partidas oficiais reais, cada um com a peça do agente que esse passo acrescentou desenhada sobre o
tabuleiro e, ao lado, as probabilidades de jogada dessa peça. A partida principal é a n.º 3 de 5 Dez (16 equipas,
2.º lugar), jogada pelo agente submetido; o solver vem da n.º 5 de 30 Nov (1.º lugar), onde ficámos isolados cedo
com 1309 células.

Os clipes não estão no repositório: geram-se com os comandos do fim (cerca de 2 minutos). Cada clipe existe com
texto (título, frase, número) e `_limpo` (só a legenda das camadas e os gráficos), para quem edita escolher. 1920×1080, 30 fps, H.264, sem som; e uma imagem de cada um (`.png`) para os slides.

## Guião

| clipe | s | o que se vê | o que se diz |
|---|---|---|---|
| `1_intro` | 6 | a partida a correr, o nosso rider a dourado | "O nosso agente é uma procura MCTS que foi ganhando peças. Vou mostrar o que cada uma vê." |
| `2_territorio` | 7 | a verde, o território que a folha conta | "A procura simula jogadas e, em cada folha, conta o território: as células a que chegamos primeiro." |
| `3_solver` | 7 | outra partida: isolados, a região que o solver enche | "Quando ficamos isolados, um solver enche a região até ao fim." |
| `4_net1` | 11 | a janela 15×15; as probabilidades da net1 | "Depois, uma rede treinada nas próprias procuras, a net1, diz à procura por onde começar. Mas só vê esta janela." |
| `5_adversarios` | 7 | os adversários marcados; 1,13 lugares | "Dentro da procura, os adversários seguem uma tabela do que os riders realmente fazem, e não a nossa rede: mais 1,13 lugares." |
| `6_mlp` | 13 | janela, blocos 4×4, 8 cabeças; as probabilidades da MLP | "Uma segunda rede vê o tabuleiro inteiro: perto em detalhe, longe em blocos. Guia toda a procura: na raiz, misturada com a net1, e em cada nó da árvore." |
| `7_sementes` | 13 | as 20 MLPs (um ponto cada), a média e a raiz; 0,89 lugares | "Por fim, a média de 20 redes iguais, só com sementes diferentes. Onde discordam, a média decide. Ganhou 0,89 lugares: é o agente que submetemos." |
| `8_final` | 6 | o fim da partida: 2.º lugar | (pausa) |

Cerca de 150 palavras em 70 s. As frases e os números estão também em `legendas.srt`.

## Como se gera

```bash
python experiments/2026-12-03-root-seeds/agent_view.py TRANSCRICOES.zip 2026-12-05/03.txt   # a vista + _numbers.npz
python experiments/2026-12-06-video/render.py experiments/2026-12-03-root-seeds/results/view_2026-12-05_03 SAIDA
python experiments/2026-12-06-video/render.py experiments/2026-12-03-root-seeds/results/view_2026-11-30_05 SAIDA --solver
# e o mesmo com --clean para as versões sem texto; precisa de Pillow e do ffmpeg
```
