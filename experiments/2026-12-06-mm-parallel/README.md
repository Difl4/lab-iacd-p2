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
MM_THREADS=8 python run.py --label par8 --games 5 --keep results/par8.jsonl
```

Nada pesado ao lado, ligado à corrente.

## Resultados

**Mesma procura.** Em 146 procuras a profundidade fixa (8 e 16 riders em 128², 6 em 24²), a mesma jogada e o mesmo
valor que o `mm_brs_fast`; com 4 núcleos, 2,6–2,8× mais rápido.

Rondas alcançadas e jogos: por correr.
