# Os minimax entre 12 MCTS submetidos, 16 riders a 1 s

**Pergunta.** Num tabuleiro cheio como o do torneio (16 riders em 128², ~1 000 casas cada), como se saem os minimax
mais recentes (`mm_mpmix`, `mm_maxn`, `mm_brs` e `mm_offensive` corrigido) no meio de 12 cópias do MCTS submetido?
Substitui `2026-11-23-mm-vs-mcts-1s`: com 5 riders, os jogos chegavam ao limite dos 2000 turnos com vários vivos e
um em cada três confrontos acabava empatado.

**Método.** 16 riders em 128², 1 s por jogada, até 2000 turnos, jogos completos (cada agente faz o seu próprio
enchimento), seeds a partir de 6 200 000. As 12 cópias do MCTS (`agents.mcts.sharp`, o que o `play.py` da raiz
importa, com todos os núcleos) partilham um processo, como em `ranking`. Os jogos correm um de cada vez.
O código é o do commit `8b7f689` (ramo `mm-faster-search`), com a mesma proteção contra suspensões, a mesma espera
pela máquina livre e o mesmo aquecimento em 128² de `2026-11-23-mm-vs-mcts-1s`. O relatório compara cada minimax com
a média dos 12 lugares do MCTS no mesmo jogo, e com os outros minimax.

Um jogo de teste de 6 turnos correu sem incidentes, a ~15 s por turno (12 × ~0,95 s do MCTS, mais os minimax).
Um jogo completo deve levar 1,5–3 h.

```bash
nohup caffeinate -is python experiments/2026-11-25-mm-vs-mcts-16/run.py --games 10 > /dev/null 2>&1 &   # lançar ou retomar
tail -f experiments/2026-11-25-mm-vs-mcts-16/results/run.log                                             # progresso
python experiments/2026-11-25-mm-vs-mcts-16/report.py                                                    # resultados até agora
touch experiments/2026-11-25-mm-vs-mcts-16/results/STOP                                                  # parar com calma
```

Lançado a 25 nov. às 15:05, para 10 jogos.

## Resultados

Terminada a 27 nov. às 00:05 (10 jogos em `results/`); falta escrever os resultados (`report.py`).
