# mm_iterative

O `mm_alphabeta` com aprofundamento iterativo: procura 1 ronda, depois 2, 3… até 0,75 s, e joga a
melhor jogada da última profundidade completa (a que fica a meio é deitada fora). Para mais cedo se
o resultado já está decidido. Chega a 5 rondas no 128×128, 6–7 no 64×64 e 8 no 32×32.

**Fontes.** AIMA 4.ª ed., §3.4.4, Fig. 3.12–3.13 (págs. 182–184 do PDF); Chess Programming Wiki,
`Iterative_Deepening.html` e `Time_Management.html` (introduções); a1k0n, "Phase 3: minimax".

**Verificação.** `tests/test_iterative.py`: com 1 ronda joga como o `mm_alphabeta`; responde antes
de prazo + 0,1 s.

**Resultados** (32×32, 20 jogos, V/E/D): contra o `greedy_space` 20/0/0; contra o `minimax` 17/1/2;
contra o `mm_alphabeta` 14/3/3. As derrotas vêm de, numa posição perdida, jogar `forward` (corrigido
no `mm_delay_loss`).
