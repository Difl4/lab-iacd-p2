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
cada lugar), `net`, `budgets` (iterações de cada rider), `layout` (obstáculos), `settings`, `stop_sealed`,
`training_file` (o ficheiro de treino completo, fora do repositório).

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

`python data/import_games.py` lê as pastas de partidas (`--lab`, por omissão `~/lab-iacd-data`) e acrescenta as
novas; pode correr-se as vezes que for preciso. Cada partida é repetida para encontrar quando cada rider morreu (as
jogadas depois da morte não contam para o `id`); numa partida de treino, os lugares da repetição têm de ser iguais aos
guardados no ficheiro. As fontes estão listadas no início do script.

## O que não está aqui

- Os ficheiros de treino completos (cada posição procurada, com as visitas da procura): ~530 MB, fora do git. O
  índice diz qual é o de cada partida (`training_file`).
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
