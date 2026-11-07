# minimax

Minimax de profundidade fixa (`DEPTH = 1` ronda) contra o oponente mais próximo; os outros contam
como paredes. Cada ronda: eu escolho, o oponente responde a saber a minha jogada (pessimista), e o
turno é jogado com `tron.standard.rules.step`. Nota: vitória `+WIN`, derrota `−WIN`, empate `0`;
senão território meu − território dele (`nb_territory`, Voronoi).

**Fontes.** AIMA 4.ª ed., §5.2 e Fig. 5.3 (págs. 302–305 do PDF) e §5.3 (pág. 315); a1k0n,
post-mortem, "Phase 3: minimax"; Saffidine et al. 2012, §1 e §4 (jogadas simultâneas).

**Resultados** contra o `greedy_space` (rank médio, V/E/D):
- 32×32, 20 jogos: 1,25 contra 1,75 — 10/10/0;
- 128×128, 40 jogos: 1,32 contra 1,68 — 14/26/0.
