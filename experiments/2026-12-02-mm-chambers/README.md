# A árvore de câmaras contra o território

**Pergunta.** O `mm_brs_chambers` (`mm_brs_fast` com a árvore de câmaras com battlefront nas folhas) joga melhor do
que o `mm_brs_fast`?

**Partidas.** 128², 8 riders (4 lugares cada, alternados), `stop_sealed`. Uma primeira corrida foi deitada fora: 12
processos disputavam 8 núcleos. Durante a corrida que conta viram-se resultados parciais (−1,12 com 4 jogos, −1,05 com
10); o número de jogos, 12, estava decidido antes.

    python experiments/2026-12-02-mm-chambers/run.py            # 0,25 s por jogada; report.py faz a tabela
    python experiments/2026-12-02-mm-chambers/fixed_depth.py    # sem relógio, a mesma profundidade para os dois
    python experiments/2026-12-02-mm-chambers/why.py            # como acabam e onde escolhem diferente

## Resultados

Positivo = as câmaras à frente (em lugares):

| jogos | câmaras | território | diferença | à frente / atrás / igual |
|---|---|---|---|---|
| 12, a 0,25 s | 4,71 | 4,29 | −0,42 [−1,35; +0,65] | 3 / 7 / 2 |
| 140, profundidade 1 | 4,36 | 4,64 | +0,28 [−0,00; +0,56] | 76 / 53 / 11 |
| 24, profundidade 2 | 4,61 | 4,39 | −0,22 [−0,89; +0,49] | 9 / 13 / 2 |

**Como acabam** (48 riders cada, a 0,25 s):

| | fechados por nós | turno do fecho | região no fecho | região < 500 |
|---|---|---|---|---|
| câmaras | 32 (67%) | 288 | 1 009 | 12% |
| território | 30 (62%) | 326 | 1 252 | 21% |

(turno e região: medianas.)

**A procura** (161 posições destas partidas, a 0,25 s): 1,30 rondas contra 2,00 antes do turno 150; 1,37 contra 2,00
até ao 300; 1,85 contra 2,21 depois. À profundidade 1 escolhem outra jogada em 21–31% das posições; à 2, em 11–26%.

**No momento do fecho já é tarde** (`seals.py`, 54 fechos por nós com uma jogada aberta): a avaliação dá mais a fechar
em 49; fechar dava ~904 células (câmaras) e 1 331 (território), ficar aberto só 75 e 100 de território nosso. Antes disso
(`before.py`), as câmaras descem de 1,02 para 0,53 da parte justa nos últimos 100 turnos; o território fica em ~0,83.
