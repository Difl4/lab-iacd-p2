# A MLP foveada na raiz e a árvore partilhada

**Pergunta.** A net1 só vê 15×15 células à volta da cabeça. Uma rede que vê também o tabuleiro distante e as cabeças
mais próximas (a MLP foveada, `agents/mcts/fovea_root.py`) dá palpites melhores à procura? Quanto deve a procura
confiar neles, e como usar os 8 núcleos do torneio?

O resultado é o agente submetido, `agents/mcts/sharp.py`: o MCTS de main com a MLP na raiz (k 1,5 até ao turno 100, a
descer até 0,5 no turno 400) e uma árvore que os 8 núcleos procuram ao mesmo tempo.

**O relatório, com as partidas animadas e a vista do que a MLP vê turno a turno, é o `report.html`**
(`python report.py`; a vista lê `results/mlp_SEED.*`, gravados por `mlp_record.py`).

## Resultados (lugares ganhos por partida, 95%)

| série | partidas | condições | resultado |
|---|---|---|---|
| k fixo contra main | 72 | 1 s, uma árvore num núcleo por lugar | k 0,5 +0,87 [+0,13; +1,61]; k 1 +0,84 [+0,02; +1,66]; k 2 −0,62 [−1,42; +0,17] |
| k ao longo da partida contra k 0,5 | 130 | idem | k 1,5→0,5 +0,84 [+0,26; +1,42]; os outros no ruído |
| k aprendido contra k 0,5 | 58 | idem | k aprendido −0,53 [−1,35; +0,30] |
| k 1,5→0,5 contra main, 8 árvores | 3 | iterações fixas ao orçamento medido de 8 núcleos | +1,04 [−1,56; +3,65]; ganhou as 3 |
| árvore partilhada contra 8 árvores | 9 | idem | +0,10 [−0,80; +0,99] |

A árvore partilhada fica por ser tão funda como uma árvore com todas as iterações (12,2 contra 8,1) por ~7% de
rapidez, e por em posições de referência ser melhor em todas as fases, ainda que no ruído.

## Ficheiros

- `agent.py`: os lugares das partidas (k fixo, os horários de k, a MLP em todos os nós, o k aprendido, a árvore
  partilhada, uma rede candidata em vez da net1).
- `paired_arms.sh`, `paired16.sh`: as partidas emparelhadas (16 lugares, sementes rodadas).
- `measure_budget.py`, `fit_budget.py`, `budget_*.json`: o orçamento de iterações de 8 núcleos, medido nos dois PCs.
- `tune_k.py`, `k_labels.py`, `k_fit.py`, `gate.py`: k afinado no conjunto de referência (`../2026-11-13-foveated-mlp`: procuras de 51 200
  iterações com a net1; boas para comparar procuras, não para julgar uma rede contra a net1).
- `measure_merge.py`, `measure_shared.py`, `bench_shared.py`, `tune_shared.py`: juntar árvores, a árvore
  partilhada, a sua rapidez e as suas jogadas.
- `tune_net.py`: redes candidatas no lugar da net1, em posições de referência.
- `mlp_record.py`, `report.py`: a vista da MLP e o relatório.

As partidas estão no arquivo (`data/games`, fontes `root-prior/*`).
