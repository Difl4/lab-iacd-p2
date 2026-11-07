# minimax

Minimax padrão (sem alfa-beta) contra o oponente mais próximo, com profundidade fixa e avaliação
por território (Voronoi). É o passo 1 de um agente de procura que vai crescendo um acrescento de
cada vez.

## A ideia

- **Dois jogadores.** Eu (MAX) e o oponente mais próximo no toro (MIN, distância de Manhattan). Os
  outros riders ficam parados: as cabeças deles já são rasto, por isso contam como parede.
- **Jogadas simultâneas → plies alternados.** Uma ronda são dois plies: eu escolho, o oponente
  responde já a saber a minha jogada (pessimista para mim) e só então o turno é jogado com
  `tron.standard.rules.step`, que trata as colisões frente-a-frente.
- **Corte e avaliação.** Ao fim de `DEPTH` rondas, ou quando alguém morre: eu morto → `-WIN`, ele
  morto → `+WIN`, os dois mortos → `0`; senão, `território[eu] - território[ele]`
  (`nb_territory`, de `tron/optimized/features.py`).
- `DEPTH = 1` (9 folhas). O território é calculado só com Numba (~0,2 ms no 128×128; a mesma
  função em Python demorava ~57 ms).
- A procura está em `search.py` (não em `standard.py`, que não pode usar Numba); `play.py` chama-a.

## Fontes

| fonte | onde | o que se usou |
|---|---|---|
| Russell & Norvig, *AIMA*, 4.ª ed. | §5.2 "Minimax search", págs. 302–304 do PDF | definição de MINIMAX(s) e de *ply* |
| idem | Figura 5.3, pág. 305 do PDF | estrutura `max_value` / `min_value` |
| idem | §5.3, pág. 315 do PDF | corte a profundidade fixa com função de avaliação |
| a1k0n, post-mortem do Google AI Challenge 2010 | secção "Phase 3: minimax" | avaliação Voronoi; jogadas tratadas como alternadas |
| Saffidine, Finnsson & Buro (2012) | §1 e §4 | o minimax clássico é para jogos sequenciais; o Tron é simultâneo, por isso sequencializamos |

## Resultados

| jogo | rank médio minimax | rank médio greedy_space | V / E / D | ms por jogada (p50) |
|---|---|---|---|---|
| 40 jogos, 128×128, com Numba | 1,32 [1,25, 1,40] | 1,68 | 14 / 26 / 0 | 0,7 |
| 40 jogos, 32×32, Python | 1,20 [1,12, 1,27] | 1,80 | 24 / 16 / 0 | 9,0 |

    python -m tron.evaluate agents.minimax.play:play agents.greedy_space.play:play --games 40 --size 128
