# Os melhores minimax contra o MCTS submetido, a 1 s

**Pergunta.** Onde estão os melhores minimax (`mm_table`, `mm_brs`, `mm_paranoid_all`, `mm_maxn`) em relação ao MCTS
que está submetido? Desde `2026-11-10-mm-vs-mcts-sizes` (onde o `mm_ordering` empatou com os MCTS com rede, em
tabuleiros pequenos e com um núcleo por lugar), nenhum minimax jogou contra o agente do torneio tal como é submetido.

**Método.** Cada jogo tem 5 riders em 128²: o MCTS submetido (`agents.mcts.sharp`, o que o `play.py` da raiz importa,
com todos os núcleos e configurado como no torneio) e os quatro minimax. Joga-se 1 s por jogada, até 2000 turnos,
jogos completos (cada agente faz o seu próprio enchimento), com seeds a partir de 6 100 000. Os jogos correm **um de
cada vez**, porque o MCTS usa os 8 núcleos e os minimax jogam à vez com ele. Compara-se o lugar no mesmo jogo:
lugar do outro − lugar do minimax, com IC 95% por reamostragem de jogos.

- **Código fixo.** É o do commit `da0b795` (o `main` de 23 nov.), tirado com `git archive` e copiado uma vez para
  `~/.cache/lab-iacd-p2/mm-vs-mcts-1s`. Alterações por fazer commit, mudanças de ramo e edições no repositório não
  entram no torneio.
- **Máquina livre.** O `run.py` espera pela hora de `--start-at`, pelos processos de `--wait-pid`, e antes de cada
  jogo pela carga média de 1 min abaixo de 3 (`--max-load`): outro trabalho nos núcleos tiraria tempo ao MCTS.
- **Suspensões.** Uma jogada, ou o intervalo entre duas, com mais de 3 s no relógio de parede invalida o jogo, que se
  repete mais tarde com o mesmo seed (`game.py`, como em `2026-11-10-mm-vs-mcts-sizes`).
- **Aquecimento.** Antes de cada jogo, uma partida descartável de 30 turnos em 128² com orçamentos mínimos, para nada
  compilar dentro de uma jogada que conta. Tem de ser em 128²: o prior da raiz do MCTS submetido
  (`agents/mcts/fovea_root.py`) só funciona nesse tamanho e dá erro num tabuleiro menor.

```bash
nohup caffeinate -is python experiments/2026-11-23-mm-vs-mcts-1s/run.py --start-at 00:30 > /dev/null 2>&1 &   # lançar ou retomar
tail -f experiments/2026-11-23-mm-vs-mcts-1s/results/run.log                                                  # progresso
python experiments/2026-11-23-mm-vs-mcts-1s/report.py                                                         # resultados até agora
touch experiments/2026-11-23-mm-vs-mcts-1s/results/STOP                                                       # parar com calma
```

Lançado a 23 nov. às 22:33 para começar às 0:30 de 24 nov. (e só depois de acabarem dois treinos de outro projeto
que estavam a ocupar a máquina). Um jogo de teste de 15 turnos correu sem incidentes: o MCTS gastou ~0,94 s por
jogada, o `mm_table` e o `mm_maxn` ~0,91 s, e o `mm_brs` e o `mm_paranoid_all` 0,75 s.

## Resultados

**Interrompida com 10 jogos** (a 24 nov. às 17:02 o computador reiniciou) e substituída por
`2026-11-25-mm-vs-mcts-16`: com só 5 riders, os jogos chegavam ao limite dos 2000 turnos com vários vivos e um em cada
três confrontos acabava empatado. 4 jogos foram deitados fora por suspensões e não chegaram a ser repetidos. Lugar médio (1 a 5), IC 95%:

| agente | lugar médio | IC 95% |
|---|---|---|
| `mm_maxn` | 2,50 | [1,90; 3,25] |
| MCTS submetido | 2,50 | [1,80; 3,35] |
| `mm_brs` | 2,85 | [2,25; 3,50] |
| `mm_paranoid_all` | 3,50 | [2,95; 4,10] |
| `mm_table` | 3,65 | [2,85; 4,45] |

Emparelhado: `mm_maxn` contra o MCTS +0,00 [−1,00; +1,00]; `mm_maxn` contra `mm_paranoid_all` +1,00 [+0,00; +1,80];
`mm_brs` contra `mm_table` +0,80 [+0,00; +1,55]. Nenhum intervalo exclui claramente o 0.
