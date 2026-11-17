# mm_brs_table

O `mm_brs` com a tabela P(seguir em frente) do `mm_table` (`agents/mm_table/opponents.py`). Duas mudanças:

1. **BRS+ com a tabela.** No nó dos adversários, o BRS experimenta as jogadas de um adversário de cada vez, e os
   outros jogam uma jogada fixa. No `mm_brs` essa jogada é a primeira que não bate (`first_safe_move`). Aqui é a
   **mais provável pela tabela**. É o BRS+ de Esser et al.: os adversários que não ramificam jogam a jogada que uma
   ordenação põe primeiro.
2. **Respostas improváveis cortadas.** Cada adversário só experimenta as jogadas a que a tabela dá pelo menos
   `CUT = 0,05` (a mais provável tem sempre ≥ 1/3). Depois de seguir em frente em estrada aberta, cada viragem vale
   ~1–4%, por isso a maior parte dos riders longe de paredes ramifica 1 vez em vez de 3.

O tempo adapta-se à máquina como no `mm_table` (`clock.py`).

**Profundidade** (30 posições 128², 8 riders, `experiments/2026-11-17-mm-opponent-table/depth.py`):

| | tempo | profundidade média | mín–máx |
|---|---|---|---|
| `mm_brs` | 0,75 s | 2,00 | 2–2 |
| `mm_brs_table` | 0,95 s | 3,60 | 3–5 |

O corte é a maior parte do ganho: à mesma profundidade, avalia menos de metade das posições
(`tests/test_mm_table.py`).

**O risco do corte:** um adversário perto de nós pode virar de propósito para nos fechar, mesmo que no geral vire
pouco. A tabela não sabe disso. É o que as partidas emparelhadas têm de mostrar.

**Fontes.** Schadd & Winands 2011 (BRS); Esser et al. (BRS+); `experiments/2026-11-12-opponent-model`.
