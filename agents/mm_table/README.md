# mm_table

O `mm_ordering`, mas os riders fora da equipa **movem-se** em vez de ficarem parados. No `mm_ordering` a procura
experimenta todas as jogadas conjuntas dos 2 adversários mais próximos (a equipa). Os outros ficam parados: as
cabeças contam no território, mas nunca avançam. Aqui, em cada ronda, cada um deles joga a sua **jogada mais
provável** segundo a tabela P(seguir em frente) do MCTS. Não ramificam, por isso a procura custa quase o mesmo.

**A tabela** (`opponents.py`, `weights/straight_staff_open.json`, cópia da do `mcts`): P(seguir em frente) segundo
a jogada anterior do rider (em frente ou virou), as jogadas livres (2 ou 3) e as células livres em frente antes de
uma parede. As duas viragens dividem o resto. Foi ajustada aos riders das outras equipas nas partidas da equipa
docente de 9–12 nov., antes de ficarem isolados (`experiments/2026-11-12-opponent-model`). Na procura do MCTS deu
+1,13 lugares [+0,61; +1,64].

- **A jogada mais provável:** em frente, a não ser que a tabela dê mais a uma viragem (logo a seguir a virar, com
  uma parede a ≤ 8 células). Entre duas viragens iguais, vai para o lado com mais estrada livre.
- **A jogada anterior** lê-se na raiz comparando as cabeças com as da nossa última chamada. Dentro da procura é a
  última jogada simulada.

**O tempo** (`clock.py`): 1 s − 50 ms de folga − 2× o maior atraso medido, em vez de 0,75 s fixos (como o
`mcts`). O atraso é quanto a procura passa do prazo, porque o prazo só se verifica em cada avaliação.

**Profundidade** (30 posições 128², 8 riders, `experiments/2026-11-17-mm-opponent-table/depth.py`):
o `mm_ordering` chega a 3,47 rondas em 0,75 s; o `mm_table` a 3,57 em 0,95 s. O tempo a mais paga o custo de mover
os outros riders, com um pouco de folga.

**Verificação.** `tests/test_mm_table.py`: as probabilidades seguem a tabela; a jogada mais provável; a jogada
anterior lida entre duas chamadas; o atraso encurta o orçamento seguinte; sem riders fora da equipa joga como o
`mm_ordering`.

**Fontes.** `experiments/2026-11-12-opponent-model`; Sturtevant 2003 (paranoico), como o `mm_paranoid`.
