# voronoi_greedy

A jogada que nos deixa mais território: o bot de Voronoi a uma jogada, o ponto de partida dos concursos de Tron
(Google AI Challenge 2010, CodinGame "Line Racing"). Para cada jogada que não bate, a cabeça avança e conta-se o
território (as células livres a que chegamos estritamente primeiro, `tron.standard.features.territory`), com os outros
parados; ganha a jogada com mais, e uma célula onde um adversário pode entrar no turno seguinte fica em último, como
no `greedy_space`. Quando ninguém alcança a nossa região, joga o enchimento partilhado (`tron.standard.fill`).

**Para que serve.** Um adversário de treino para o `mcts`, não um candidato. Bots assim erguem paredes contra os
vizinhos e selam cedo regiões grandes, que foi o que as outras equipas fizeram na execução semanal 1 (isoladas entre
os turnos 128 e 544 com 2 500–5 200 células). O `greedy_space` não faz isso: só conta o espaço alcançável, sem ver
quem chega primeiro.

**Fontes.** a1k0n, post-mortem do Google AI Challenge 2010 (a avaliação de Voronoi); fórum CodinGame "Line Racing".

**Verificação.** `tests/test_agent_contract.py` (protocolo, jogadas legais, tempo, os dois gémeos a concordar).
