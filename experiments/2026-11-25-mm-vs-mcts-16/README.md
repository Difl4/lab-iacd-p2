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

**Terminada com 10 jogos** (25 a 27 nov.; os jogos 6200006 a 6200009, interrompidos por suspensões, foram repetidos
do início). Nenhum chegou ao limite: duraram 1 037 a 1 294 turnos. Lugar médio (1 a 16; ao acaso seria 8,5), IC 95%:

| agente | lugar médio | IC 95% | turnos vivo (média) |
|---|---|---|---|
| MCTS submetido (os 12 lugares) | 7,61 | [6,85; 8,36] | 884 |
| `mm_brs` | 8,70 | [6,40; 10,90] | 836 |
| `mm_maxn` | 9,40 | [6,65; 12,15] | 695 |
| `mm_mpmix` | 11,90 | [9,70; 14,10] | 587 |
| `mm_offensive` | 14,65 | [13,30; 15,65] | 423 |

Emparelhado, no mesmo jogo: a média dos 12 lugares do MCTS menos o lugar do minimax (positivo = o minimax acaba à
frente), com o IC por reamostragem dos jogos:

| agente | contra o MCTS | IC 95% | à frente / atrás / empate |
|---|---|---|---|
| `mm_brs` | −1,09 | [−3,41; +1,41] | 3 / 7 / 0 |
| `mm_maxn` | −1,79 | [−4,71; +1,14] | 4 / 6 / 0 |
| `mm_mpmix` | −4,29 | [−6,40; −2,00] | 2 / 8 / 0 |
| `mm_offensive` | −7,04 | [−8,12; −5,62] | 0 / 10 / 0 |

- **O MCTS ganhou os 10 jogos** (o 1.º lugar foi sempre de uma das 12 cópias). O melhor lugar de um minimax foi um
  2.º: o `mm_maxn` no jogo 6200004 e o `mm_brs` no 6200005.
- **`mm_brs` e `mm_maxn` não se separam do MCTS** nem um do outro (`mm_brs` contra `mm_maxn`: +0,70 [−3,15; +4,65]).
  Com 10 jogos de 16 riders, os intervalos têm 5 a 6 lugares de largura.
- **`mm_mpmix` fica atrás do MCTS** (o intervalo exclui o 0), mas não se separa do `mm_brs` (−3,20 [−7,20; +0,80])
  nem do `mm_maxn` (−2,50 [−5,90; +0,65]). Ver a ressalva abaixo.
- **`mm_offensive` é o último**: atrás do MCTS e do `mm_brs` nos 10 jogos (contra o `mm_brs`: −5,95 [−7,60; −4,25]),
  e último ou empatado em último em 6 dos 10. É o que vive menos (423 turnos em média).
- **Tempo:** nenhum minimax excedeu 1 s. Uma jogada de uma das cópias do MCTS excedeu-o (jogo 6200001) e foi
  jogada como `forward`.

**Ressalva sobre o `mm_mpmix`.** O código é o do commit `8b7f689`. Aí o `mm_brs_fast`, que o `mm_mpmix` usa no modo
paranoico (quando lidera por pelo menos 200 casas), tinha a tabela de nós feita para 8 riders: 21 ramos por nó dos
adversários. Com 16 riders há até 45 ramos, e o código compilado não verifica limites. Por isso os ramos 21 a 44
liam e escreviam nas entradas de outros nós e, nos últimos nós da tabela, fora dela. O valor de cada ramo não muda,
mas a ordem pela qual os ramos são tentados pode vir de outro nó. Isto foi corrigido depois (`MAX_RIDERS = 17` no
commit `0221223`, e a proteção em `_child_of`). Não sabemos quanto custou aqui. Os outros três minimax não usam o
`mm_brs_fast`.
