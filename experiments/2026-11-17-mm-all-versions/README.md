# Todos os minimax desde o mm_paranoid_all

**Pergunta.** Como se comparam todas as versões do minimax desde o `mm_paranoid_all`, nas mesmas partidas? Em
particular, as duas novas: o `mm_maxn` (max-n em vez de paranoico) e o `mm_offensive` (estratégia ofensiva dirigida).

**Partidas** (`run.py`, `game.py`): 128², 8 riders por partida, um lugar para cada versão:

| agente | o que acrescenta |
|---|---|
| `mm_paranoid_all` | paranoico contra os 2 mais próximos, todas as cabeças no território |
| `mm_fill` | + enchimento quando fica isolado |
| `mm_ordering` | + ordenação pelas melhores jogadas da profundidade anterior |
| `mm_table` | + os riders fora da equipa movem-se pela tabela, relógio adaptável |
| `mm_brs` | Best-Reply Search sobre todos os adversários vivos |
| `mm_brs_table` | `mm_brs` + BRS+ pela tabela + respostas improváveis cortadas |
| `mm_maxn` | `mm_table` com max-n em vez de paranoico |
| `mm_offensive` | `mm_maxn`, com os nossos níveis a atacar o líder da equipa |

**Todos a 0,25 s por jogada**, como em `../2026-11-17-mm-opponent-table`, para caber em poucas horas e para que só o
algoritmo mude. Atenção: o `mm_maxn` e o `mm_offensive` não têm alfa-beta, por isso a 0,25 s veem menos rondas do que
os outros, mais do que veriam a 1 s. Sementes a partir de 5 900 000. O enchimento final é jogado pelo solver
partilhado (`stop_sealed`), como na experiência anterior.

    nohup caffeinate -i python experiments/2026-11-17-mm-all-versions/run.py > /dev/null 2>&1 &
    python experiments/2026-11-17-mm-all-versions/report.py

Retoma onde parou; `touch results/STOP` deixa acabar os jogos a meio e não começa mais nenhum.

**Verificação antes de lançar:** uma partida em 32² (semente 1) com as 8 versões, todas a ~250 ms por jogada,
0 incidentes. Uma partida não diz nada sobre quem é melhor.

**Resultados (200 jogos, terminado a 18 nov.).** Lugar médio, 1 = ganhou, 8 = último:

| agente | lugar médio (IC 95%) | vitórias | turnos sobrevividos |
|---|---|---|---|
| `mm_brs` | 3,84 [3,58; 4,09] | 14,0% | 1554 |
| `mm_table` | 3,88 [3,62; 4,15] | 17,5% | 1542 |
| `mm_paranoid_all` | 4,00 [3,76; 4,25] | 11,5% | 1497 |
| `mm_ordering` | 4,08 [3,80; 4,34] | 16,5% | 1460 |
| `mm_maxn` | 4,08 [3,83; 4,33] | 11,0% | 1474 |
| `mm_brs_table` | 4,10 [3,83; 4,38] | 15,5% | 1452 |
| `mm_fill` | 4,14 [3,85; 4,41] | 12,5% | 1464 |
| `mm_offensive` | 7,87 [7,77; 7,96] | 0,0% | 186 |

Emparelhado por jogo (> 0: o primeiro à frente):

- **Os sete primeiros não se distinguem.** Todos os intervalos se sobrepõem. A 0,25 s por jogada, nenhuma das
  versões desde o `mm_paranoid_all` se mostra melhor do que as outras.
- **`mm_maxn`** contra `mm_paranoid_all` −0,08 [−0,47; +0,31], `mm_fill` +0,05 [−0,35; +0,46], `mm_ordering`
  −0,01 [−0,43; +0,41], `mm_table` −0,20 [−0,60; +0,20], `mm_brs` −0,24 [−0,62; +0,14], `mm_brs_table`
  +0,02 [−0,40; +0,42]. Trocar o paranoico pelo max-n não o torna nem melhor nem pior, mesmo sem alfa-beta.
  Com menos jogos pareceu à frente (24 jogos) e depois atrás do `mm_brs` (48 jogos); era ruído.
- **`mm_offensive`** fica atrás de todos em 191 a 199 dos 200 jogos (−3,73 a −4,03), nunca ganhou e morre por
  volta do turno 186. É a direção do jogador OMIX de Zuckerman et al. (§4.1, Exp. 3), mas muito mais forte.
  Hipótese, não medida: nos nossos níveis ignora o próprio espaço e fecha-se a perseguir o líder. A versão com
  fonte para o corrigir seria o MP-Mix completo, que só ataca acima do limiar `To`.
- Nenhuma jogada passou de 1 s (máximo 745 ms, no `mm_fill`), 0 incidentes, 0 jogos falhados.
