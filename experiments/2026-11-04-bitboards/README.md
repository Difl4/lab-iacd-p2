# Bitboards contra BFS (e Rust contra Numba)

**Pergunta.** Um tabuleiro em bits (uma linha de 128 células = 2 palavras de 64 bits) torna mais
rápidos os dois cálculos que todos os agentes fazem a cada jogada, `space` (células alcançáveis) e
`territory` (células a que cada rider chega primeiro)? E o Rust ganha ao Numba nos mesmos algoritmos?

**Como.** `boards.py` joga 10 jogos com seed (14 riders: 10 `greedy_space` + 4 `safe_random`) e guarda,
nos turnos 10, 100, 300, 600, 1000 e 1500, as chamadas que um agente faz: para cada rider vivo e cada
jogada livre, `space` e `territory` com a cabeça já na célula nova (1047 consultas). `bench.py`:

1. verifica primeiro que **todas as implementações dão exatamente o mesmo resultado em todas as
   consultas** (Python só numa amostra fixa de 25 por fase);
2. mede o tempo por chamada: 15 rondas, com as implementações por ordem aleatória em cada ronda (uma
   variação de frequência do CPU afeta todas por igual); mediana e intervalo interquartil;
3. um só núcleo (`taskset -c 4`), `NUMBA_NUM_THREADS=1`, compilação fora da medição.

Implementações: o `nb_space`/`nb_territory` atuais; o mesmo BFS sem `%` (a volta ao toro por
comparação); bitboard a visitar as 128 linhas em cada onda; bitboard a visitar só as linhas junto à
fronteira; o fallback atual em Python puro; e um bitboard em Python puro (o tabuleiro inteiro como um
inteiro de 16384 bits). Rust: os mesmos algoritmos em `rust/src/lib.rs`, chamados por `ctypes` (e uma função vazia para
medir o custo da chamada).

```bash
python boards.py                                   # results/queries.npz (não versionado; ~15 s)
(cd rust && cargo build --release)                 # opcional: sem isto, o Rust fica de fora
NUMBA_NUM_THREADS=1 taskset -c 4 python bench.py   # results/<máquina>.json e .csv
```

## Resultados

Ryzen 7 8845HS, modo performance, Python 3.13.16, NumPy 2.5.4, Numba 0.68.1, rustc 1.99.1
(`target-cpu=native`, como o Numba), commit `f0b8f96` (+ esta pasta). Microssegundos por chamada
(mediana de 15 rondas; intervalo interquartil e rondas em bruto em `results/`). Cada linha inclui o
custo de chamar a partir do Python: 0,11 µs no Numba, 0,31 µs no Rust via `ctypes`.

| `space` | turno 10 | 100 | 300 | 600 | 1000 | 1500 |
|---|---|---|---|---|---|---|
| Numba BFS atual | 149 | 132 | 17.3 | 10.1 | 7.7 | 6.1 |
| Numba BFS sem `%` | 71 | 65 | 8.7 | 5.1 | 4.0 | 3.1 |
| Numba bitboard, linhas da fronteira | 62 | 80 | 12.8 | 7.0 | 5.8 | 4.5 |
| Rust BFS | 44 | 41 | 5.7 | 3.6 | 2.9 | 2.4 |
| Rust bitboard | 47 | 62 | 10.3 | 5.8 | 4.9 | 3.9 |
| Python BFS (fallback atual) | 7379 | 6542 | 851 | 508 | 395 | 288 |
| Python bitboard (inteiro grande) | 671 | 1050 | 368 | 243 | 246 | 177 |

| `territory` | turno 10 | 100 | 300 | 600 | 1000 | 1500 |
|---|---|---|---|---|---|---|
| Numba BFS atual | 220 | 190 | 116 | 65 | 36 | 20 |
| Numba BFS sem `%` | 158 | 134 | 78 | 44 | 22 | 11 |
| Numba bitboard, linhas da fronteira | 138 | 167 | 105 | 60 | 35 | 20 |
| Rust BFS | 115 | 102 | 61 | 33 | 19 | 11 |
| Rust bitboard | 111 | 130 | 82 | 50 | 33 | 21 |
| Python BFS (fallback atual) | 39111 | 34656 | 21454 | 12825 | 6554 | 3680 |

## Conclusões

- **Bitboards: não compensam, nem em Numba nem em Rust.** Só ganham no tabuleiro quase vazio (turno
  10) e perdem a partir do turno 100 (0,5–0,8× do BFS na mesma linguagem). Uma inundação em bits faz
  uma onda por cada passo de distância, e depois das primeiras dezenas de turnos as regiões são
  corredores longos: muitas ondas com poucas células cada. A versão que visita as 128 linhas em todas
  as ondas chega a ser 17× mais lenta.
- **O ganho certo é tirar o `%` do BFS atual: 2× no `space` e 1,4–1,8× no `territory`**, com o mesmo
  algoritmo e o mesmo resultado. O `%` é uma divisão inteira, feita duas vezes por vizinho. Aplicado
  em `tron/optimized/features.py` (`_neighbour`), com `tests/test_kernel_speed.py` a impedir que volte;
  as linhas "atual" acima são o código antes dessa mudança.
- **Rust contra Numba, o mesmo BFS: 1,3–1,6× no `space`, 1,0–1,4× no `territory`** (a vantagem
  encolhe no fim do jogo). Perto da medição anterior com C no `territory` (≤ 1,4×). O Rust não corre no
  `play.py` do torneio, por isso cada função passaria a existir em duas linguagens.
- **Sem Numba, o bitboard em Python ganha ao BFS em Python: 11× no tabuleiro vazio, 1,6–6× depois.**
  Isto conta se o torneio correr o `play.py` sem Numba (o fallback). Empacotar o tabuleiro custa 3 µs.
- Limites: os tabuleiros vêm de agentes simples (`greedy_space` enche o tabuleiro de forma diferente de
  um agente forte); o bitboard tem 128 colunas fixas; é um microbenchmark de kernels, não uma medição
  de jogos.
