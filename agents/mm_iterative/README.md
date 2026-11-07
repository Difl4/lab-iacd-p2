# mm_iterative

O `mm_alphabeta` com aprofundamento iterativo: procura 1 ronda, depois 2, 3… até 0,75 s, e joga a
melhor jogada da última profundidade completa (a que fica a meio é deitada fora). Para mais cedo se
o resultado já está decidido.

**Fontes.** AIMA 4.ª ed., §3.4.4, Fig. 3.12–3.13 (págs. 182–184 do PDF); Chess Programming Wiki,
`Iterative_Deepening.html` e `Time_Management.html` (introduções); a1k0n, "Phase 3: minimax".

**Verificação.** `tests/test_iterative.py`: com 1 ronda joga como o `mm_alphabeta`; responde antes
de prazo + 0,1 s.
