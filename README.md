# lab-iacd-p2 — Tron Light-Cycle

## Introdução

Este repositório contém o Projeto 2 de Laboratório de Inteligência Artificial e Ciência de Dados
(2026/2027): desenvolver um agente autónomo para o jogo Tron. No Tron, cada jogador conduz
uma mota de luz que deixa um rasto permanente, e quem bater num rasto é eliminado. Ganha quem
sobreviver mais tempo. Todos jogam ao mesmo tempo num tabuleiro partilhado e cada jogada tem
um limite de tempo.

O repositório tem:

- o jogo: um motor que segue as regras do enunciado (`project2.pdf`) e uma janela pygame para
  humanos e agentes (`tron/`);
- o agente submetido: `play.py` na raiz, que joga a cópia selada em `submission/` do
  `agents.mcts.sharp` (MCTS com redes treinadas por Expert Iteration; ver "O agente submetido");
- os outros agentes que desenvolvemos e comparámos, um por pasta (`agents/`), entre eles a família
  minimax (`agents/mm_*`);
- as experiências, cada uma com o seu README, código e resultados (`experiments/`, índice em
  `experiments/README.md`), e os dados de partidas (`data/`);
- o relatório (`docs/relatorio/relatorio.pdf`) e a apresentação (`docs/apresentacao/`).

## Regras do jogo

**Tabuleiro.** Grelha de 128×128 células em forma de toro: quem sai pela esquerda entra pela
direita, e quem sai por cima entra por baixo. Não há paredes fixas.

**Rastos.** Todas as células por onde um jogador passa ficam ocupadas para sempre, mesmo
depois de esse jogador ser eliminado.

**Movimentos.** Em cada turno, todos os jogadores vivos escolhem ao mesmo tempo uma de três
jogadas relativas à direção atual:

| Jogada | Efeito |
|--------|--------|
| `forward` | avança uma célula em frente |
| `left` | vira 90° à esquerda e avança uma célula |
| `right` | vira 90° à direita e avança uma célula |

Não é possível inverter a marcha.

**Posições iniciais.** Os jogadores começam numa grelha regular espalhada pelo tabuleiro,
cada um na sua linha e coluna, para que todos tenham o mesmo espaço à volta. Em cada jogo a
grelha é deslocada, as posições são sorteadas e cada jogador começa numa direção aleatória.

**Colisões.** Um jogador é eliminado quando entra numa célula ocupada. Se vários jogadores
entrarem na mesma célula no mesmo turno, são todos eliminados. A célula onde um jogador morre
também fica ocupada.

**Fim do jogo.** O jogo acaba quando resta no máximo um jogador vivo, ou ao fim de 2000 turnos.

**Classificação.** Quem é eliminado mais tarde fica mais bem classificado. Jogadores eliminados
no mesmo turno empatam, tal como todos os que estiverem vivos no fim. Quem empata fica com a
média das posições que ocupa: por exemplo, dois jogadores empatados em 1.º ficam ambos com 1,5.

**Tempo.** No torneio, cada IA tem 1,5 segundos por jogada (1 s no enunciado; 1,5 s desde os
resultados de 24 nov., `MOVE_LIMIT_S` em `tron/engine.py`). Se passar do tempo, der um erro ou
devolver uma jogada inválida, joga `forward` e o incidente fica registado.

## Como correr

```bash
pip install -r requirements.txt    # ou: conda env create -f environment.yml && conda activate tron
python -m tron.gui                 # 2 humanos (WASD vs setas)
python -m tron.gui human human human --size 64 --speed 10
python -m tron.gui human play      # humano contra o play.py (o agente submetido)
python -m tron.gui human agents.greedy_space.play   # ou contra qualquer agente de agents/
python -m pytest                   # todos os testes (pip install pytest)
```

Controlos: P1 `WASD`, P2 setas, P3 `IJKL`, P4 teclado numérico `8456`.
`ESPAÇO` começa/pausa, `R` recomeça, `ESC` sai. As teclas dão a direção absoluta
desejada; o jogo converte-a no movimento relativo (`forward`/`left`/`right`).

Opções: `--size` (128), `--max-turns` (2000), `--speed` turnos/s (15), `--cell` píxeis (6), `--seed`.

## Ligar uma IA

Qualquer módulo com a função do enunciado serve de jogador:

```python
def play(board, position, opponent_heads):
    return "forward"   # ou "left" / "right"
```

- Na janela: `python -m tron.gui human nome_do_modulo` (ou só bots: `python -m tron.gui play play`).
- Sem janela, para experiências rápidas:

```python
from tron.engine import play_game
game = play_game([bot_a, bot_b, bot_c], seed=0)
print([(r.name, rank) for r, rank in game.ranking()])
```

## Ambiente de simulação partilhado (para treinar e avaliar)

A base que todos usamos antes de qualquer modelo: simular muitos jogos depressa, com as regras
exatamente iguais às do `tron/engine.py`, e avaliar agentes com números comparáveis.

**Duas versões de tudo, iguais por construção.** Cada função existe duas vezes:

- `tron/standard/` — versão legível em Python/NumPy. É a referência, e é o que o `play.py` usa se o
  torneio não tiver Numba.
- `tron/optimized/` — a mesma função compilada com Numba, com o prefixo `nb_`, os mesmos argumentos e
  o mesmo resultado (`space` ↔ `nb_space`). 158–269× mais rápida (medido com `python -m tron.bench`).

Uma função nova escreve-se primeiro em `standard/`, testa-se, e só depois se passa para `optimized/`.
Os testes não se duplicam: cada teste corre contra as duas versões (`tests/test_twins.py`, dicionário
`IMPLS`) e ainda contra uma referência independente (as regras contra o `engine.py`, jogo a jogo).
O mesmo vale para os agentes (secção seguinte): versão legível + versão `nb_`. Modelos treinados
(redes) não precisam de gémeo: são pesos + um forward em NumPy.

**Codificação** (`tron/encoding.py`): direções 0 norte, 1 este, 2 sul, 3 oeste; jogadas 0 forward,
1 left, 2 right; tabuleiro uint8 (0 livre, 1 rasto).

| ficheiro | o que faz |
|---|---|
| `tron/standard/rules.py` · `tron/optimized/rules.py` | um turno do jogo em arrays (`step` / `nb_step`), classificação |
| `tron/standard/features.py` · `tron/optimized/features.py` | espaço alcançável, território (quem chega primeiro), janela rodada, células disputadas, features por jogada |
| `tron/optimized/batch.py` | os mesmos kernels sobre muitos jogos em paralelo (todos os cores) |
| `tron/env.py` | `VecTron`: ambiente vetorizado para treino |
| `tron/evaluate.py` | torneios com seeds no motor de referência: rank médio com IC 95%, vitórias, tempos, incidentes |
| `tron/agent.py` | transforma uma pasta de `agents/` numa função `play()` (escolhe a versão Numba se existir) |
| `tron/bench.py` | medições de velocidade |

**Treinar** — uma rede pode jogar todos os riders ao mesmo tempo; os outros slots jogam um baseline
compilado dentro do passo:

```python
from tron.env import VecTron
env = VecTron(games=256, riders=6, size=32, seed=0,
              learner="all",             # ou um número de slots por jogo; os restantes jogam `opponents`
              opponents="safe_random",   # qualquer agente com optimized.py: "greedy_space", "agents.<nome>"
              obs=("window", "moves"),   # janela 31×31 rodada (3 canais) e features por jogada
              reward="rank")             # (n - rank)/(n - 1) no fim do jogo, ou "survival"
obs = env.reset()
obs, reward, info = env.step(actions)    # actions: (games, riders); jogos acabados recomeçam sozinhos
```

`riders=(2, 6)` sorteia o número de riders por jogo. Um jogo com seed s começa exatamente como
`TronGame(n, size, seed=s)`. A observação `"moves"` é cara (território 3× por rider): medir antes de a usar.

**Avaliar** — sempre no motor de referência, como no torneio:

```bash
python -m tron.evaluate agents.<nome>.play:play agents.greedy_space.play:play agents.greedy_space.play:play --games 200
python -m tron.bench               # velocidade nesta máquina
python -m pytest                   # todos os testes (o unittest salta metade: muitos são funções pytest)
```

## Agentes: uma pasta por agente

Cada agente vive na sua pasta em `agents/`, com tudo o que é dele; o código comum fica em `tron/`.

```
agents/
  _template/        # copiar para começar: cp -r agents/_template agents/<nome>
  greedy_space/     # baseline do enunciado (espaço alcançável)
  safe_random/      # baseline aleatório que não bate
  forward/          # sempre em frente: limite inferior, e exemplo de agente sem gémeos
  <nome>/
    play.py         # play(board, position, opponent_heads) — normalmente: play = make_play(__package__)
    standard.py     # policy(board, heads, heading, alive, me, u) — versão legível
    optimized.py    # nb_policy(...) — gémeo Numba (opcional)
    weights/        # modelos treinados: .npz, forward em NumPy
    train/          # código de treino: o único sítio onde se importa torch/TF
    README.md       # a ideia, como foi avaliado, resultados
```

Regras: um agente usa `tron/` à vontade e **pode construir sobre
outro agente** (uma variante que reutiliza a procura ou a política de outro, como `from agents.mm_alphabeta.search
import ...`), mas nunca importa o `play.py` de outro agente (guarda estado e compila no import) e os agentes nunca
se importam em ciclo; o que serve a todos continua a ir para `tron/` por merge request; `standard.py` nunca
importa um `optimized.py`, nem o seu nem o de outro agente; tudo o que é pesado (imports, pesos, compilação) acontece no import, nunca
dentro de `play()`. O `tests/test_agent_contract.py` encontra cada pasta sozinho e verifica o protocolo,
jogadas legais num 128×128, o tempo (< 0,9 s) e que os dois gémeos escolhem a mesma jogada.

Qualquer agente com `optimized.py` pode ser adversário no treino: `VecTron(..., opponents="agents.<nome>")`.
**O que o torneio corre: `submission/`.** O `play.py` da raiz importa só `submission/`, uma cópia selada do agente
vencedor da competição interna, com o código compilado. A versão submetida (`submission/RELEASE.json`: 4 dez.,
commit `cb51704`) é `agents.mcts.sharp`:

- o MCTS sobre as nossas jogadas (`agents/mcts/`), com a `net1` (Expert Iteration) como probabilidades a priori,
  os adversários simulados por uma tabela ajustada às partidas das outras equipas, e o enchimento de fim de jogo
  quando ficamos isolados;
- uma só árvore partilhada pelos 8 núcleos;
- na raiz, as probabilidades da `net1` misturadas com as da MLP foveada, mais afiadas na abertura, e as da MLP
  também em todos os nós abaixo da raiz (desde 22–23 nov.; `experiments/2026-11-20-root-prior`);
- desde 4 dez., as probabilidades da MLP na raiz são a média de 20 MLPs treinadas da mesma forma com sementes
  diferentes: ganha 0,89 ± 0,72 lugares por partida em 163 partidas emparelhadas (`experiments/2026-12-03-root-seeds`).

Nada que se junte ao `main` em `tron/`, `agents/` ou `experiments/` muda o que
joga no torneio até à próxima versão:

```bash
python -m tron.release agents.mcts.sharp:play <python com numba 0.61.0> <0.63.1> <0.67.0>
```

O `tron/release.py` joga o agente (um jogo inteiro e a primeira jogada de um de 16) para saber que módulos e
ficheiros usa, copia-os para `submission/` com os imports reescritos para `submission.*`, compila o código para cada
versão de Numba que o Nix pode instalar (0.61.0 em nixos-25.05, 0.63.1 em 25.11 e 26.05, 0.67.0 em unstable) e para a
nossa (0.68.1), e só termina se a cópia jogar exatamente como o original e se um import numa pasta nova não compilar
nada. O `submission/RELEASE.json` guarda o agente, o commit e o hash de cada ficheiro. Nunca se edita `submission/` à
mão.

**Porquê.** Compilar a procura de raiz custa ~77 s, mais do que os 30 s que o torneio espera pelo processo do agente.
O código compilado é identificado por um hash das fontes; quando ele estava na raiz, o hash cobria `tron/`, `agents/` e
`experiments/` inteiros, e um merge que não reconstruiu a cache (24 nov.) deixou-nos fora de todos os jogos de 25 nov.
(`worker did not respond within 30.000s`). Agora o hash cobre só `submission/`. O `tests/test_submission.py` verifica
que o agente na raiz só carrega código de `submission/`, que `submission/` não foi editado depois da versão, que um
import numa pasta nova não compila nada, que responde à chamada exata a tempo e que o `packages.txt` está bem formado.

## Requisitos (secção 3 do enunciado) e onde estão

| # | Requisito | Implementação |
|---|-----------|---------------|
| 1 | Tabuleiro 128×128 toroidal, sem paredes | `advance()` com `%`; `--size` |
| 2 | Cada célula visitada fica trilho permanente, mesmo após a morte | `TronGame.step` |
| 3 | Movimentos simultâneos `forward`/`left`/`right`; inverter é ilegal | `turn()`, `relative_move()` |
| 4 | Posições iniciais em grelha regular, cada jogador na sua linha e coluna | `start_positions()` |
| 5 | Grelha deslocada, posições sorteadas e direção inicial aleatória em cada jogo | `start_positions()` (com `seed`) |
| 6 | Morre quem entra num trilho | `TronGame.step` |
| 7 | Quem disputa a mesma célula no mesmo turno morre (todos) | `TronGame.step` |
| 8 | Células atravessadas num movimento fatal também ficam trilho | `TronGame.step` |
| 9 | Fim com ≤1 vivo ou ao atingir o limite de turnos (2000) | `TronGame.over` |
| 10 | Classificação por sobrevivência; empates partilham a média das posições | `TronGame.ranking()` |
| 11 | Protocolo `play(board, position, opponent_heads)`: cópia privada do tabuleiro (0 livre/1 ocupado), `(linha, coluna, direção)` | `TronGame.observation()` |
| 12 | Timeout (1 s no enunciado; 1,5 s desde os resultados de 24 nov., `MOVE_LIMIT_S`), exceção ou resposta ilegal ⇒ `forward` e incidente registado | `ask_agent()` |

## Ficheiros

- `tron/engine.py` — modelo do jogo (regras, sem dependências gráficas).
- `tron/gui.py` — janela pygame para humanos e/ou bots.
- `tests/test_engine.py` — testes de cada regra.
- `play.py` — o ponto de entrada do torneio: importa só `submission/`, a cópia selada de `agents.mcts.sharp`; ver "O que o torneio corre".
- `submission/` — o agente submetido com o código compilado para cada versão de Numba (`python -m tron.release`); nunca se edita à mão.
- `packages.txt` — pacotes Nix extra para o torneio (Numba).
- `agents/` — um agente por pasta, cada um com o seu README; ver "Agentes: uma pasta por agente".
- `tron/standard/`, `tron/optimized/`, `tron/env.py`, `tron/evaluate.py`, `tron/release.py` — ver "Ambiente de simulação partilhado" e "O que o torneio corre".
- `experiments/` — uma pasta por experiência (README, código, resultados); índice em `experiments/README.md`.
- `data/` — partidas guardadas (das execuções semanais e das nossas); ver `data/README.md`.
- `docs/relatorio/` — o relatório (`relatorio.tex`, `relatorio.pdf`); `docs/apresentacao/` — a apresentação.
- `tests/test_twins.py`, `tests/test_vectron.py`, `tests/test_evaluate_play.py`, `tests/test_agent_contract.py` — as duas versões contra o motor, o ambiente, a avaliação, o protocolo, e o contrato de cada agente.
- `tests/test_submission.py`, `tests/test_release.py` — o agente na raiz só carrega `submission/`, responde a tempo e não compila nada no import.
