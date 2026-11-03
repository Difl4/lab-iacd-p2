# lab-iacd-p2 — Tron Light-Cycle

Jogo Tron do Projeto 2 de Lab IA & CD, com as regras do enunciado (`project2.pdf`).
Para já: jogador contra jogador numa janela pygame, e um motor pronto para ligar IAs.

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
