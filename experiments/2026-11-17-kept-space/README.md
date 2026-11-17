# O espaço que guardamos

**Pergunta.** Nas partidas da equipa docente chegamos ao turno 200 com tanto território como as melhores equipas, mas
isolamo-nos mais tarde e numa região mais pequena. Três mudanças na procura atacam as causas que se veem no código. Alguma
delas, ou as três juntas, faz-nos guardar mais espaço e acabar mais à frente?

## 1. O diagnóstico (`stats.py staff`, `results/staff.txt`)

As 28 partidas da equipa docente no arquivo (9 a 17 nov.), refeitas. Para cada rider: o território (células a que chega
primeiro) no turno 200, o turno em que fica isolado, as células da região nesse turno, e **guardado** = região ao isolar
/ território no turno 200 (só os riders isolados depois do turno 200). Medianas:

| equipa | riders | lugar médio | território no t. 200 | isolado no turno | região | guardado |
|---|---|---|---|---|---|---|
| `ihavenomouthbutimustscream` | 24 | 3,98 | 1 104 | 221 | 1 267 | **0,93** |
| `MotoGPt` | 20 | 4,90 | 910 | 206 | 922 | 0,70 |
| **nós** | 28 | 5,23 | **1 192** | **333** | 635 | **0,56** |
| `tron-labs` | 20 | 5,67 | 992 | 240 | 678 | 0,64 |
| `aarv_the_legacy` | 28 | 6,21 | 751 | 144 | 588 | 0,91 |

Temos o maior território no turno 200 de todas as equipas e somos os últimos a ficar isolados, mas guardamos pouco mais de
metade. A equipa mais forte guarda 0,93. Nas 8 partidas de 16 e 17 nov. fomos sempre nós que nos isolámos
(`../2026-11-17-tournaments`). Amostra pequena por equipa (20–28 riders), mas o padrão é o mesmo em todos os dias.

O que no código explica isto:

1. **A folha não distingue o disputado do selado.** `leaf_value` conta uma célula a que chegamos primeiro como nossa,
   mesmo que um adversário ainda a possa tomar. A folha `life` (`MCTS_LEAF=life`, `../2026-11-10-life-leaf`) conta a
   disputada por metade; foi medida só com 6 riders contra nós próprios e o `greedy_space`, que não selam cedo.
2. **Ninguém nos ataca na simulação.** A tabela prevê bem o que os outros fazem *em média*; nenhum adversário simulado
   tenta cortar-nos, por isso o território disputado parece seguro.
3. **A procura vê ~12–16 jogadas à frente** (10 árvores × 7 000 iterações numa posição de 12 nov.), e o detetor de erros
   põe o turno decisivo de um auto-fecho, em mediana, 25 turnos antes do fecho (`../2026-11-08-mistake-finder`).

## 2. O que mudou no agente (tudo desligado por omissão)

| opção | o quê | onde |
|---|---|---|
| `MCTS_HOSTILE=k:q` | os `k` adversários mais próximos por células livres (na raiz) trocam, com probabilidade `q` em cada passo simulado, a jogada do seu modelo pela jogada livre que mais aproxima a cabeça da nossa (distância no toro) | `standard.hostile_moves` |
| `MCTS_ROLLOUT=d` | uma linha que sai da árvore viva joga mais `d` passos antes de a folha ser avaliada: os adversários como na árvore, nós uma jogada livre que não entra num beco, ao acaso | `standard.rollout_move` |
| folha `life` mais rápida | `nb_front_territory` numa só pesquisa em largura: a fronteira é marcada durante o enchimento, distância e dono numa só matriz | `optimized.nb_front_territory` |
| geração | `generate.py --leaf life --hostile K Q --rollout D`: partidas de treino jogadas pela procura com estas opções, para uma rede que imite a mesma procura | `agents/mcts/train/generate.py` |

Desligadas, as opções não tiram nenhum número aleatório a mais: a árvore é exatamente a de antes (testado). Os dois
gémeos dão as mesmas árvores com cada opção e com a tabela dos adversários; a fronteira de uma só passagem é igual à do
gémeo legível em 935 posições (`tests/test_mcts_kept_space.py`). Cada lugar lê as suas (`MCTS_HOSTILE_B`, ...).

**Custo** por iteração e por árvore, 10 árvores em paralelo, numa posição de 12 nov. com a `net1` e a tabela
(`cost.py`, portátil ligado à corrente; a bateria em modo de poupança dobra os tempos e torna-os ruidosos):

| | turno 60 (15 riders) | turno 150 (12 riders) |
|---|---|---|
| o agente submetido | 122–131 µs | 93–106 µs |
| folha `life` | 212 µs | 161 µs |
| hostil 1:0,5 | 124 µs | 92 µs |
| rollout 8 | 136 µs | 105 µs |
| rollout 16 | 158 µs | 101 µs |

O hostil é quase de graça; o rollout de 8 custa ~10%. A folha `life` custa ~1,6× a do território, ou seja, ~40% menos
iterações em 1 s. A função que a calcula (`nb_front_territory`), medida sozinha contra a versão anterior no mesmo
processo (melhor de 3 × 3 000 chamadas, a bateria): 218 → 178 µs no turno 60 e 178 → 147 µs no turno 150, de ~2,35×
para ~1,9× o `nb_territory`.

## 3. A arena (`run.py`, `game.py`, `report.py`)

17 riders em 128², como no torneio. Cinco variantes nossas, dois lugares cada, todas com a `net1`, a tabela das outras
equipas e a contagem por adversário, **800 iterações por jogada**, um núcleo por lugar:

| lugar | variante |
|---|---|
| A (`play`) | o agente submetido |
| B (`play_b`) | A + folha `life` |
| C (`play_c`) | A + o adversário mais próximo hostil, metade das vezes (`1:0.5`) |
| D (`play_d`) | A + rollout de 8 passos |
| E (`play_e`) | A + `life` + hostil + rollout + o corte na raiz (`MCTS_ROOT_CUT=0.2`, `../2026-11-10-root-veto`) |

e 7 riders que não são nossos: 3 `voronoi_greedy` (erguem paredes contra os vizinhos e selam cedo, como as outras
equipas) e os minimax `mm_brs_table`, `mm_table`, `mm_ordering` e `mm_paranoid_all`, a 0,25 s por jogada. Os lugares
rodam com a semente. Cada partida acaba quando todos estão isolados (`--stop-sealed`: o solver comum enche e estima).

**Limites:** 10 dos 17 lugares são nossos (no torneio somos 1 de 17); os minimax jogam com um terço do seu tempo; 800
iterações fixas em vez de 1 s, por isso a folha `life` e o rollout não pagam aqui o seu custo em iterações. Uma variante
que ganhe aqui tem de ser confirmada a 1 s.

**Regra, fixada antes dos resultados.** 200 partidas (sementes 9 600 000–9 600 199). Por partida, a diferença de uma
variante = lugar médio dos dois lugares de A − o dos dois dela (> 0: a variante ficou à frente), intervalo de 95% por
reamostragem de partidas. Uma variante passa à confirmação a 1 s se o limite inferior for > 0. Medidas secundárias, sem
decisão: o território no turno 200, o turno do isolamento, a região e o guardado de cada variante (`stats.py`). Uma
leitura intermédia às 48 partidas, que não decide nada.

```bash
nohup caffeinate -i python experiments/2026-11-17-kept-space/run.py --games 200 --par 8 > /dev/null 2>&1 &
tail -f experiments/2026-11-17-kept-space/results/run.log
python experiments/2026-11-17-kept-space/report.py               # o resultado até agora
touch experiments/2026-11-17-kept-space/results/STOP             # parar com calma (as partidas a meio acabam)
```

O código é copiado para `~/.cache/lab-iacd-p2/kept-space` na primeira execução; `--fresh-code` copia de novo. Uma partida
durante a qual a máquina adormeceu não é guardada e volta à fila. **Ligar o portátil à corrente**: a bateria e a tampa
fechada adormecem o Mac apesar do `caffeinate -i`, e então nenhuma partida chega ao fim (a primeira tentativa, a 17 nov.
às 10h53, perdeu as 27 que começou assim). Com 8 partidas em paralelo, conta-se ~15 min por partida.

## Resultados

Por correr.

## Ficheiros

- `stats.py`: o espaço guardado por rider, nas partidas da equipa docente (`staff`) ou nas da arena (`arena`).
- `game.py`, `run.py`: uma partida e a fila de partidas (copiados de `../2026-11-17-mm-opponent-table`).
- `report.py`: as diferenças emparelhadas contra A e o espaço guardado por variante.
- `cost.py`: o custo por iteração de cada opção (secção 2).
- `results/staff.txt`: a tabela da secção 1, completa.
