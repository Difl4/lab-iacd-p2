# Detetor de erros

Explicação completa, com a partida real ao lado da resgatada: [`report.html`](report.html).

**Pergunta.** Quando a nossa rede fica fechada numa região pequena (< 50 células), onde estava o erro, e havia
fuga?

**Método.** Para cada evento: testar a partir de turnos cada vez mais atrás (2, 4, 8, … até 256) se o rider ainda
escapa quando jogado por um professor forte (MCTS sem rede, 6 400 iterações; ou o minimax paranoico, 0,75 s) durante
20 jogadas e depois pela rede; escapar = vivo, 20 turnos depois do fecho original, numa região de 500+ células. O
último turno com fuga é o turno decisivo; a jogada de fuga é o rótulo. Depois, o teste de robustez: a mesma fuga com
os 2 adversários mais próximos a procurar (3 200 iterações), 3 sementes.

## Resultados

- 668 eventos em partidas das gerações 1 e 2: 472 já estavam perdidos 256 turnos antes; 196 tinham fuga. Destes,
  87 são erros reais (jogada ≠ fuga) e em 109 a rede jogou a fuga e foi fechada mais tarde.
- Dos 87 rótulos, 40 são robustos (escapam nas 3 repetições), 12 frágeis e 35 só escapavam porque os adversários
  jogavam sem procurar. Nos robustos, o turno decisivo fica em mediana 25 turnos antes do fecho (de 1 a 201); a
  fuga foi encontrada pelo minimax em 31 e pela MCTS sem rede em 9.
- **Banco de erros** (os rótulos robustos como teste): a rede treinada com eles acerta as posições em que treinou
  e quase nenhuma das de teste. Decorou-as.
- **Exemplos de fecho:** em 51 dos 94 eventos em que jogámos a fuga, um adversário tapou a passagem; a sua jogada é
  um exemplo de como fechar (`trap_build.py`).
- **Auto-fechos** (`selfseal_scan.py`, 300 partidas): 7,6 por partida fechamo-nos com a nossa própria jogada; quase
  nunca no lado menor de dois lados fechados (1 caso), e 4,5 por partida ao lado de uma zona maior mas disputada. Para
  saber quais destes são erros é preciso o teste de fuga.

## Ficheiros

- `mistake_loop.py` (o detetor), `mistake_lost.py` (segunda passagem pelos eventos "perdidos": com a continuação
  do rider a procurar em vez de jogar a jogada de topo da rede, 19 de 120 tinham fuga, 7 da geração 1 e 12 da 2),
  `robust.py`, `blunder.py`; `labels_build.py`, `trap_build.py` (dados de treino); `selfseal_scan.py`.
- `results/`: cada evento com todas as linhas de teste (cada jogada de cada rider desde o turno testado), comprimido.
- `python report.py` regenera o relatório.
