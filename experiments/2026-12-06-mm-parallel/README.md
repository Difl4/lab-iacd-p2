# O minimax em vários núcleos (`mm_brs_par`)

**Pergunta.** O `mm_brs_fast` procura num só núcleo; a máquina do torneio tem 8. Repartir a procura pelos núcleos
(YBWC no nó dos adversários da raiz, [`agents/mm_brs_par`](../../agents/mm_brs_par)) leva-o mais fundo em 0,75 s, e
isso nota-se nos jogos?

Uma porta a sério (100 jogos) teria de jogar um jogo de cada vez (~45 min cada, ~3 dias), porque o agente ocupa
todos os núcleos. Aqui fica só uma ideia: as rondas alcançadas e 5 jogos.

## Correr

```bash
MM_THREADS=8 python experiments/2026-12-06-mm-parallel/depth.py --positions 30
cd experiments/2026-12-06-mm-parallel
MM_THREADS=8 caffeinate -i python run.py --label par8_125 --seconds 1.25 --games 5 --keep results/par8_125.jsonl
```

Nada pesado ao lado, ligado à corrente.

## Resultados

**Mesma procura.** Em 146 procuras a profundidade fixa (8 e 16 riders em 128², 6 em 24²), a mesma jogada e o mesmo
valor que o `mm_brs_fast`; com 4 núcleos, 2,6–2,8× mais rápido.

**Rondas alcançadas em 0,75 s** (as 30 posições 128² de `depth.py`, 8 riders no início; 6 dez., nada mais a correr;
`results/depth.txt`):

| núcleos (`MM_THREADS`) | `mm_brs_fast` | `mm_brs_par` | ganho | mediana | máx. |
|---|---|---|---|---|---|
| 4 | 2,27 | 2,83 | +0,56 | 2 → 3 | 3 → 3 |
| 8 | 2,30 | 2,87 | +0,57 | 2 → 3 | 3 → 3 |
| 10 | 2,27 | 2,97 | +0,70 | 2 → 3 | 3 → 3 |

- O paralelo chega à 3.ª ronda em quase todas as posições, onde o sequencial fica na 2.ª em ~70%. Nunca chega à
  4.ª: cada ronda custa um fator grande (3 jogadas nossas × 21 ramos dos adversários, menos os cortes), e 2,6–2,8×
  só chega para fechar a ronda que estava a meio.
- Os núcleos de eficiência quase não acrescentam: de 4 para 8 núcleos, +0,04 rondas; para 10, +0,14. Neste Mac só 4
  núcleos são rápidos; o i7-9700 do torneio tem 8 iguais, onde o ganho deve ser maior do que o medido aqui com 8.
- O tempo fica dentro do limite: a jogada mais lenta, 0,758 s.

**Com 1,25 s por jogada** (o limite do torneio é 1,5 s desde 24 nov., `tron/engine.py`; os minimax usam 0,75 s por
omissão; `depth.py --seconds 1.25`, `results/depth_125.txt`):

| núcleos | `mm_brs_fast` | `mm_brs_par` | mediana | máx. |
|---|---|---|---|---|
| 4 | 2,70 | 2,93 | 3 → 3 | 3 → 3 |
| 8 | 2,43 | 3,00 | 2 → 3 | 3 → 3 |

- Com 8 núcleos e 1,25 s, o paralelo acaba a 3.ª ronda nas 30 posições, mas nunca chega à 4.ª: a 4.ª custa mais do
  que ~1,7× o tempo e ~2,7× os núcleos juntos.
- O sequencial dá 2,70 e 2,43 em duas corridas iguais (4 e 8 núcleos só mudam o paralelo): perto da fronteira entre
  a 2.ª e a 3.ª ronda, a medida varia ±0,3 com o estado da máquina.

Jogos: por correr (5 jogos, noutro computador igual a este).
