# lab-iacd-p2 — Tron Light-Cycle

## Introdução

Este repositório contém o Projeto 2 de Laboratório de Inteligência Artificial e Ciência de Dados
(2026/2027): desenvolver um agente autónomo para o jogo Tron. No Tron, cada jogador conduz
uma mota de luz que deixa um rasto permanente, e quem bater num rasto é eliminado. Ganha quem
sobreviver mais tempo. Todos jogam ao mesmo tempo num tabuleiro partilhado e cada jogada tem
um limite de tempo.

Para já o repositório tem o jogo em si: um motor que segue as regras do enunciado
(`project2.pdf`) e uma janela pygame para jogar humano contra humano. O motor já está
preparado para ligar IAs com a função `play` pedida no torneio.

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

**Tempo.** No torneio, cada IA tem 1 segundo por jogada. Se passar do tempo, der um erro ou
devolver uma jogada inválida, joga `forward` e o incidente fica registado.

## Como correr

```bash
pip install -r requirements.txt
python -m tron.gui                 # 2 humanos (WASD vs setas)
python -m tron.gui human human human --size 64 --speed 10
python -m tron.gui human play      # humano contra o play.py (quando existir)
python -m unittest                 # testes das regras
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
| 12 | Timeout de 1 s, exceção ou resposta ilegal ⇒ `forward` e incidente registado | `ask_agent()` |

## Ficheiros

- `tron/engine.py` — modelo do jogo (regras, sem dependências gráficas).
- `tron/gui.py` — janela pygame para humanos e/ou bots.
- `tests/test_engine.py` — testes de cada regra.
