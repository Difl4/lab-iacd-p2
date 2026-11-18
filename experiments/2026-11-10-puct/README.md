# A constante do PUCT

**Pergunta.** A seleção com a rede (`select_puct`, `agents/mcts/standard.py`) escolhe a jogada com maior
`q + c · prior · √N / (1 + n)`: o valor médio mais um bónus guiado pela rede. A constante `c` (`MCTS_PUCT`) está em
1,0 desde o início e nunca foi afinada. Com menos `c`, a procura confia mais nos valores que já mediu; com mais,
segue mais a rede e explora as jogadas que ela sugere. Na forma do torneio (6 riders), 0,5 ou 2,0 jogam melhor do que
1,0?

Os valores estão em [0, 1] (lugar normalizado), não em [−1, 1] como no AlphaZero, por isso o nosso 1,0 equivale a um
bónus já relativamente grande. Não há uma resposta óbvia: mede-se.

**Método.** O banco de ensaio de `2026-11-10-life-leaf` (`paired6.sh`), com 3 variantes e 2 lugares cada, sem
`greedy_space`: `play` (c = 1,0, o agente por omissão), `play_b` (c = 0,5), `play_c` (c = 2,0). Tudo o resto igual
(`net1`, adversários a ≤ 7 casas pela rede, folha do território). 6 riders, 128², 0,25 s por jogada, um núcleo por
lugar, `--stop-sealed`, limite de 3 000 turnos, lugares rodados pela semente.

**Regra (fixada antes dos resultados).** 48 partidas, sementes 9 920 000–9 920 047. Por partida, a diferença = lugar
médio de c = 1,0 − lugar médio da alternativa (> 0: a alternativa é melhor). Uma alternativa substitui 1,0 se o limite
inferior do intervalo de 95% da diferença for > 0; se as duas passarem, a de maior média. Senão, fica 1,0. São duas
comparações, por isso um falso positivo é um pouco mais provável do que 5%: um resultado à justa deve ser repetido
antes de mudar o agente.

```bash
CODE=. PY=python OUT=experiments/2026-11-10-puct/results/run1 FIRST=9920000 COUNT=48 PAR=8 BUDGET=0.25 \
  SEATS="agents.mcts.play:play agents.mcts.play:play_b agents.mcts.play:play_c agents.mcts.play:play agents.mcts.play:play_b agents.mcts.play:play_c" \
  EXTRA_B="MCTS_PUCT_B=0.5" EXTRA_C="MCTS_PUCT_C=2.0" bash experiments/2026-11-10-life-leaf/paired6.sh
python experiments/2026-11-10-life-leaf/summarise.py experiments/2026-11-10-puct/results/run1 experiments/2026-11-10-puct/results/run1_seats.json
python data/import_games.py paired puct/run1 experiments/2026-11-10-puct/results/run1/seed_*.json \
  --nets play=puct1.0 play_b=puct0.5 play_c=puct2.0 --note "..."
python experiments/2026-11-10-life-leaf/report.py --source puct/run1 --seats experiments/2026-11-10-puct/results/run1_seats.json --base puct1.0
```

## Resultados (48 partidas, 262 680 jogadas, 0 incidentes)

**Pela regra, a constante fica em 1,0**: nenhuma alternativa tem o limite inferior do intervalo acima de 0.

Lugar médio (6 riders, todos MCTS, por isso a média é 3,5): c = 1,0 3,45; c = 0,5 3,51; c = 2,0 3,54.

| alternativa − c = 1,0, por partida | c = 0,5 | c = 2,0 |
|---|---|---|
| lugar (> 0: a alternativa é melhor) | −0,05 [−0,58; +0,48] | −0,09 [−0,64; +0,46] |
| turno em que fica isolado | +64 [−22; +149] | +88 [−9; +185] |
| turnos vividos depois de isolado | −27 [−212; +158] | −78 [−277; +122] |
| turnos vividos no total | +37 [−140; +213] | +10 [−169; +190] |

- A constante não se nota nos lugares entre 0,5 e 2,0: a procura com a `net1` é pouco sensível a quanto segue a rede,
  nesta gama e a 0,25 s.
- As duas alternativas tendem a ficar isoladas mais tarde (c = 2,0 por +88 turnos, intervalo quase todo positivo),
  sem ganho de lugar.
- 7 das 48 partidas chegaram ao limite de 3 000 turnos.
- A execução foi interrompida às 17:52 com 42 partidas; as sementes 9 920 042–047 correram depois, com o mesmo código
  e as mesmas definições (`one_game.sh` salta as já jogadas). A jogada mais lenta foi de 833 ms (mediana por lugar:
  263 ms); as acima de 600 ms são todas das sementes 9 920 002–014, com a máquina ocupada, em todas as variantes.
  Com o limite de 1 s, 0 incidentes.

As partidas estão no arquivo, origem `puct/run1`; `results/run1_seats.json` tem, por lugar, o turno em que ficou
isolado, os turnos vividos, a jogada mais lenta e os incidentes.
