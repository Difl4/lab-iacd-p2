# Tabuleiros para gerar situações apertadas

Tabela e uma partida inteira de cada tabuleiro: [`report.html`](report.html).

**Pergunta.** Num 128² vazio com 17 riders, fechos e armadilhas são raros. Que tabuleiros de treino dão mais
dessas situações pelo mesmo cálculo? (O agente é sempre julgado no 128² vazio.)

**Método.** Partidas de treino normais (17 riders, `net2`, 800 iterações, 8 riders fracos) em 128², 96², 64² e no
128² com obstáculos (rastos de construtores aberto / quase fechado / fechado, e rastos reais de partidas guardadas).
Por milhão de iterações: exemplos de treino, colapsos (metade das células de Voronoi perdidas em 10 ou 30 turnos, ou
morte) e armadilhas (fechado em < 50 células).

## Resultados (razão para o 128² vazio, pelo mesmo cálculo)

- Exemplos de treino: iguais em todos (~1 100 por milhão de iterações).
- 64²: 3,3× os colapsos em 10 turnos, 9,6× as armadilhas. 96²: 1,6× e 2,2×.
- Rastos reais: 1,9× e 1,9×. Construtores: 1,2–1,5× e 1,1–1,5×. (12 partidas por tipo de obstáculo.)
- Por medir: se treinar nestas partidas melhora o jogo no 128² vazio. O fatorial da geração 3 usa 64² 40%,
  construtores quase fechado 20% (passagens para fechar), rastos reais 20% e 96² 20%; o "fechado" só separa os
  riders em 7 de 12 partidas e ficou de fora.

## Ficheiros

- `variant_stats.py` (o resumo por partida; usa a contagem de Voronoi de `leafbench.py`). As partidas: arquivo
  `data/games`, origens `board-variants/*`; geradas com `agents/mcts/train/generate.py --size 64|96` ou
  `--obstacles built:open|almost|closed` / `--obstacles trails --obstacle-games PASTA`.
- `results/*.jsonl`: uma linha por partida. `python report.py` regenera o relatório.
