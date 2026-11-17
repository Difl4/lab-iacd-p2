# Partidas guardadas

Todas as partidas que jogámos e guardámos, num só sítio: `games/index.jsonl` (uma linha por partida) e
`games/<origem>/<id>.npz` (as jogadas). Cerca de 5 KB por partida.

## Identificação

O `id` de uma partida é a própria partida: um hash do tamanho do tabuleiro, das posições e direções iniciais, das
células ocupadas antes do primeiro turno e de todas as jogadas. A mesma partida guardada duas vezes (outra pasta,
outro formato) tem o mesmo `id` e uma só linha (as outras origens ficam em `also`); duas partidas com a mesma
semente e jogadas diferentes têm `id`s diferentes. A semente e a origem ficam no índice para procurar.

## Cada linha do índice

`id`, `source` (de onde vem: `loop/gen_002`, `gen3-recipe/run1`, `board-variants/64`, `weekly/2026-11-09`, …),
`seed` (a semente do nosso motor; nas partidas da equipa docente, `staff_seed`, que não é nossa), `size`, `riders`,
`turns`, `ranks` (lugar final de cada rider; 1 = ganhou), `date`, `file`, e conforme a origem: `seats` (quem jogou em
cada lugar), `nets`, `net`, `budgets` (iterações de cada rider), `iterations` (o custo da partida), `layout`
(obstáculos), `settings`, `stop_sealed`.

## Usar

```python
from tron import archive
rows = archive.query(source="gen3-recipe/run1")        # ou size=64, seed=..., qualquer campo
game = archive.load(rows[0]["id"])                    # moves (turnos, riders): 0 frente, 1 esquerda, 2 direita;
                                                      # starts (riders, 3): linha, coluna, direção 0 N 1 E 2 S 3 W
```

Para ver uma partida: `experiments/gameview.py` (`frames(None, game["moves"], game["size"],
start=(game["starts"][:, :2], game["starts"][:, 2]))`).

## Acrescentar partidas

`data/import_games.py`, com o nome da origem e as pastas ou ficheiros a ler:

```bash
python data/import_games.py training loop/gen_003 --size 128 PASTA... --note "como foram geradas"
python data/import_games.py paired gen3-recipe/run4 FICHEIRO... --nets play=net1 play_b=N1R
python data/import_games.py transcripts weekly/2026-11-16 transcricoes.zip
```

`training`: os `.npz` de `agents/mcts/train/generate.py`; `paired`: os ficheiros de `tron.evaluate --out` (com
jogadas); `transcripts`: o zip da equipa docente. Pode correr-se as vezes que for preciso: uma partida já guardada
mantém a sua linha. Cada partida é repetida para encontrar quando cada rider morreu (as jogadas depois da morte não
contam para o `id`); numa partida de treino, os lugares da repetição têm de ser iguais aos guardados no ficheiro.

## O que não está aqui

- Os ficheiros de treino completos (cada posição procurada, com as visitas da procura): ~530 MB, fora do git;
  encontram-se pela origem e pela semente.
- O torneio interno de 7 de novembro: esses ficheiros só têm resultados, não jogadas (estão em
  `experiments/ranking`).

## Redes

`nets/`: as redes treinadas nas experiências (as submetidas estão em `agents/mcts/weights/`). Todas com a mesma
forma da `net1` (janela 15, MLP 256-128); usam-se com `MCTS_NET=data/nets/<nome>.npz`.

| rede | dados de treino | experiência |
|---|---|---|
| `A`, `H1`, `H2`, `H3` | 40 partidas de cada braço (`gen3-recipe/arm_*`) | `experiments/2026-11-09-gen3-recipe`, execução 1 |
| `AMIX` | as 40 de `A` + partidas de tabuleiros alternativos | execução 2 |
| `W` | 40 partidas com 0–8 riders fracos (5–100 iterações) | execução 2 |
| `N1R` | os dados da `net1` (piloto + geração 1), treinados de novo | execuções 3 e 4 (o controlo) |
| `N1L` | `N1R` + os rótulos de fuga do detetor de erros | execuções 3 e 4 |
| `N1LT` | `N1L` + os exemplos de fecho | execução 4 |
| `N1V_new` | 150 partidas geradas com a `net1` e o valor aprendido nas folhas (`value_plugs_local`) | `experiments/2026-11-10-leaf-value`; com o valor aprendido, pior do que `net1` + território (−2,35 [−4,21; −0,49] em 20 partidas, leitura intermédia) |
| `N1V_all` | essas 150 + as gerações 1 e 2 do ciclo | idem (−1,99 [−3,65; −0,34], leitura intermédia) |
| `N1V_new_T2` | a `N1V_new` com a camada da política a dividir por 2 (política mais plana) | idem, diagnóstico |
| `net_plain`, `net_mix` | partidas de geração no 128² vazio (`board-variants/train_128`) / misturadas com os outros tabuleiros (64, 96, quase construído, rastos) | `experiments/2026-11-08-board-variants`; a 800 iterações, `mix` − `plain` −0,15 [−0,62; +0,32] em 107 partidas: sem diferença |
