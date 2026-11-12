# Torneio, dia 2 (10 de novembro)

As quatro partidas refeitas e animadas: [`report.html`](report.html).

- 4 partidas, **8 equipas** (entraram `ihavenomouthbutimustscream` e `AAA`), 128², 1 s, jogadas na noite de 9 para
  10. Ficámos em **5.º de 8**: lugar médio 4,13, 0 vitórias. As duas equipas novas ficaram em 1.º (2,50) e 2.º
  (2,75, 2 vitórias). Entre o 2.º e o 6.º há 1,5 lugares de diferença: amostra pequena.
- 0 tempos excedidos, 0 erros, 0 jogadas ilegais. O mesmo agente do dia 1 (MCTS + `net1`).
- **Em 3 das 4 partidas isolámo-nos a nós próprios** (a única célula nova a tocar a nossa região no turno do
  isolamento era a nossa): turnos 342, 369 e 598, regiões de 2 827, 962 e 284 células, enchidas quase na perfeição.
  É o padrão do detetor de erros (`../2026-11-08-mistake-finder`) e o que os rótulos de fuga (N1L) tentam corrigir.
- A outra partida acabou num choque de frente no turno 561 (lugar 5,5, partilhado).
- Ficheiros: as transcrições (a pasta `2026-11-10/` do zip; a `2026-11-09/` são as partidas do dia 1) e a folha
  da equipa docente; `report.py` (regenera a página e confirma que as mortes das transcrições se reproduzem). As
  partidas estão no arquivo, origem `weekly/2026-11-10`.
