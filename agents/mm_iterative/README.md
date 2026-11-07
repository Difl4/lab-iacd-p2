# iterative

O `agents/alphabeta` com aprofundamento iterativo: procura 1 ronda, depois 2, depois 3… até acabar o
prazo de 0,75 s, e joga a melhor jogada da última profundidade completa. Fora de `policy` e `search`,
o código é uma cópia do alfa-beta. Passo 4 do agente de procura.

## A ideia

- `search(state, depth)` é o alfa-beta com profundidade `depth`.
- `policy` chama-o com 1, 2, 3… rondas. `evaluate` verifica o relógio; se o prazo passou, lança
  `OutOfTime` e essa profundidade é deitada fora.
- Para mais cedo quando o resultado está decidido (vitória ou derrota garantida).
- Se nem a profundidade 1 acabar, joga a primeira jogada que não bate.
- Depende da velocidade da máquina, por isso não é determinístico.

Profundidade atingida (com Numba, nesta máquina): **5 rondas** no 128×128, 6–7 no 64×64, 8 no 32×32.
Em Python puro seria 1, 2 e 3.

## Fontes

| fonte | onde | o que se usou |
|---|---|---|
| Russell & Norvig, *AIMA*, 4.ª ed. | §3.4.4, Figuras 3.12–3.13, págs. 182–184 do PDF | aprofundamento iterativo; o trabalho repetido custa pouco |
| Chess Programming Wiki | `Iterative_Deepening.html` e `Time_Management.html`, introduções | parar a meio e usar a jogada da iteração anterior |
| a1k0n, post-mortem | secção "Phase 3: minimax" | quando o tempo acaba, deitar fora a profundidade a meio |

## Resultados

`tests/test_iterative.py`: com 1 ronda joga igual ao alfa-beta; responde antes de prazo + 0,1 s.

| adversário | jogos | tabuleiro | rank médio iterative | adversário | V / E / D |
|---|---|---|---|---|---|
| greedy_space | 20 | 32×32 | 1,00 | 2,00 | 20 / 0 / 0 |
| alphabeta (1 ronda) | 20 | 32×32 | 1,35 [1,15, 1,55] | 1,65 | 13 / 0 / 7 |

Usa sempre os 0,75 s por jogada.

**Problema conhecido.** Perde 7 em 20 contra o alfa-beta, que só vê 1 ronda. Uma causa provável:
quando uma profundidade dá derrota garantida em todas as jogadas (`-WIN`), fica com a primeira
jogada dessa profundidade, que é `forward`, e deita fora a jogada da profundidade anterior, que
podia aguentar mais tempo. Como a procura é pessimista (o oponente sabe a minha jogada), isto
acontece mais do que devia.
