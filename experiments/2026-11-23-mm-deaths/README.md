# Como acabam os minimax

**Pergunta.** Antes de mudar mais alguma coisa nos minimax: como é que perdem? Ficam fechados numa região pequena,
chocam de cabeça, perdem células no enchimento, ou é um rider fora da equipa que os fecha?

**Partidas.** As 327 partidas 128² com 8 riders de `../2026-11-17-mm-all-versions` (200) e
`../2026-11-17-mm-opponent-table` (127), repetidas a partir das jogadas guardadas: 2 616 riders. Os minimax jogaram a
0,25 s por jogada; os MCTS da segunda experiência a 800 iterações fixas, não o agente do torneio. As duas experiências
foram jogadas com `stop_sealed`: um rider fechado na sua região (nenhum outro lá pode entrar) passa a ser movido pelo
solver partilhado, e cada lugar guarda o turno do fecho.

    python experiments/2026-11-23-mm-deaths/deaths.py results/riders.jsonl     # ~5 s em 8 núcleos
    python experiments/2026-11-23-mm-deaths/report.py                          # as tabelas (results/report.txt)

**Como se classifica** (`deaths.py`):

- **fechado por nós:** só a nossa jogada fecha a última passagem (o teste do `selfseal_scan.py` de
  `../2026-11-08-mistake-finder`). Para estes fechos, as outras jogadas legais no turno anterior, com os outros
  parados: que região tem cada uma, e se essa também fica fechada.
- **fechado pela equipa / por um rider de fora:** a cabeça desse rider ainda tocava a nossa região no turno anterior.
  Uma cabeça encostada mantém a região aberta, por isso o fecho dá-se quando esse rider segue em frente e o seu rasto
  tapa a passagem. Equipa = os 2 adversários vivos mais próximos, os mesmos contra quem os minimax procuram.
- **choque de cabeças:** morreu a entrar numa célula em que outro rider entrou no mesmo turno.
- **choque:** morreu a entrar num rasto sem outro rider envolvido.

## Resultados

**Como acaba cada rider** (parte dos seus riders; lugar médio entre parênteses):

| agente | riders | fechado por nós | pela equipa | por um de fora | choque de cabeças | choque |
|---|---|---|---|---|---|---|
| `mm_paranoid_all` | 327 | 68% (4,4) | 22% (3,6) | 10% (3,0) | — | — |
| `mm_fill` | 200 | 60% (4,5) | 32% (3,6) | 8% (3,2) | — | — |
| `mm_ordering` | 327 | 67% (4,4) | 21% (3,9) | 12% (3,3) | — | — |
| `mm_table` | 327 | 60% (4,3) | 28% (3,8) | 11% (3,0) | 0% | — |
| `mm_brs` | 327 | 60% (4,1) | 26% (3,7) | 12% (2,8) | 1% (4,2) | 1% (6,7) |
| `mm_brs_table` | 327 | 66% (4,4) | 26% (3,7) | 6% (3,6) | 2% (5,9) | — |
| `mm_maxn` | 200 | 62% (4,2) | 22% (3,9) | 12% (2,8) | 4% (7,2) | — |
| `mm_offensive` | 200 | 6% (6,6) | 2% (8,0) | 1% (4,5) | 4% (7,5) | 88% (8,0) |
| MCTS (800 it.) | 254 | 33% (4,1) | 47% (4,0) | 19% (3,4) | 0% | — |
| `greedy_space` | 127 | 31% (7,5) | 60% (7,2) | 9% (5,8) | — | — |

**Os fechos por nós** (minimax sem o `mm_offensive`: 1 294 de 2 035 riders):

| agente | fechos por nós | turno (mediana) | região (mediana) | havia uma jogada aberta | região dessa jogada (mediana) |
|---|---|---|---|---|---|
| `mm_paranoid_all` | 222 | 339 | 1 036 | 94% | 4 788 |
| `mm_ordering` | 219 | 344 | 1 077 | 96% | 3 863 |
| `mm_table` | 197 | 357 | 1 200 | 94% | 4 268 |
| `mm_brs` | 197 | 344 | 1 207 | 92% | 3 994 |
| `mm_maxn` | 124 | 339 | 1 222 | 90% | 3 510 |
| MCTS (800 it.) | 85 | 516 | 988 | 94% | 1 226 |

**O lugar segue a região no fecho** (todos os minimax fechados):

| região no fecho | riders | lugar médio | fechados por nós |
|---|---|---|---|
| < 250 | 95 | 7,09 | 73% |
| 250–500 | 174 | 6,50 | 79% |
| 500–1 000 | 481 | 5,63 | 74% |
| 1 000–1 500 | 496 | 4,19 | 70% |
| 1 500–2 000 | 316 | 2,58 | 62% |
| ≥ 2 000 | 468 | 1,84 | 43% |

- **Os minimax acabam quase todos fechados numa região**: 96–100% dos riders de cada versão (sem o
  `mm_offensive`). Choques de cabeças: 18 em 2 035 riders. Choques num rasto: 3. Para os nossos minimax, os choques
  de cabeças não são um problema.
- **O enchimento também não é.** O solver enche 99,6–99,7% do limite superior (`nb_usable`) da região, em média
  2–3 células perdidas por rider. Não há aqui nada a ganhar.
- **Em 60–68% dos casos fechamo-nos com a nossa própria jogada**, por volta do turno 340, numa região mediana de
  ~1 100 células. Em 90–96% desses fechos havia outra jogada que, com os outros parados, ficava numa região aberta,
  em mediana 3 500–5 700 células. Em 984 dos 1 294 fechos (76%) fechámo-nos do lado mais pequeno. O MCTS fecha-se a
  si próprio em 33% dos casos e mais tarde (turno 516).
- **É o tamanho da região no fecho que decide o lugar**: de 7,1 abaixo de 250 células a 1,8 acima de 2 000. 31% dos
  minimax fechados chegam vivos ao turno 2000: uma região de ~1 650 células fechada no turno 350 já chega para isso.
- **Fechados por um rider fora da equipa**: 6–12%. Com o lugar médio mais baixo (melhor) de todas as formas de acabar
  (2,8–3,6), porque quem nos fecha de longe costuma deixar-nos uma região grande. Não é aqui que se perde.

**O que isto quer dizer para a lista de tarefas.** Os minimax perdem na escolha da região quando o tabuleiro se
parte, por volta do turno 300–400: aceitam fechar-se do lado mais pequeno. Isso aponta para a avaliação (o território
de Voronoi conta como nossas células disputadas que depois não ficam connosco, e não vê que a jogada nos fecha) e
para a profundidade. Não aponta para os choques de cabeças nem para o enchimento.

**Limites.** "Havia uma jogada aberta" é um teste de uma jogada com os outros parados, não uma prova de fuga: a
região aberta pode estar disputada e fechar-se logo a seguir. A prova seria o teste de fuga do detetor de erros
(`../2026-11-08-mistake-finder/mistake_loop.py`: o rider jogado por um professor forte a partir de turnos cada vez
mais atrás). Não corremos esse teste aqui: o `proof.py` de que o script depende não está no repositório, e o teste
custa ~1 s por jogada simulada, centenas de segundos por fecho. Os minimax jogaram a 0,25 s e os MCTS a 800
iterações, não ao tempo do torneio.

## Ficheiros

- `deaths.py`: repete as partidas e escreve uma linha por rider e partida.
- `report.py`: as tabelas.
- `results/riders.jsonl`: as 2 616 linhas; `results/report.txt`: a saída do `report.py`.
