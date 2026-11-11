# mm_fill e mm_ordering contra os MCTS, em vários tamanhos de tabuleiro

**Perguntas.** Onde está a linha minimax em relação ao MCTS, com e sem rede? Desde o `mm_paranoid` (0,27 frente à
`net1` no ranking) nenhum minimax jogou diretamente contra o MCTS. E o `mm_ordering` é melhor do que o `mm_fill`? Contra
15 `greedy_space` (32 jogos) ficou 0,36 lugares atrás, dentro do ruído, apesar de chegar ~0,6 rondas mais fundo com o
mesmo valor.

**Método.** Em cada jogo, 6 riders: `mm_fill`, `mm_ordering`, MCTS com `net0`, `net1`, `net2` e sem rede (UCB1), configurados
como no ranking (`MCTS_PUCT=1.0`, `MCTS_OPPONENTS=7`, um núcleo por lugar). Jogos completos (cada agente faz o seu
próprio enchimento), 1 s por jogada, 2000 turnos no máximo. Tabuleiros de 32², 48² e 64², intercalados: 1.º jogo em
32², 2.º em 48², 3.º em 64², 4.º em 32², …, 60 por tamanho, seeds 5 300 000 em diante. Com 6 riders, 64² dá ~680
células por rider (o torneio, 17 riders em 128², ~960); 32² e 48² são jogos mais curtos e apertados.
Compara-se o lugar no mesmo jogo: lugar do outro − lugar do minimax, com intervalo de 95% por reamostragem de jogos.

**Pode-se fechar o portátil.** Cada jogo corre num processo próprio e só fica guardado se a máquina nunca adormeceu
durante ele (`game.py`: uma jogada, ou o intervalo entre duas, com mais de 3 s no relógio de parede). Um jogo
interrompido por uma suspensão é repetido mais tarde, com o mesmo seed. Antes do jogo a contar, cada processo joga
uma partida descartável num 16² com tempos curtos: sem isso, o MCTS sem rede compilava a sua procura na primeira
jogada, em mais de 3 s (os primeiros 6 jogos caíram assim, como "suspensão"). O código é copiado uma vez para
`~/.cache/lab-iacd-p2/mm-vs-mcts-sizes` e todos os jogos correm dessa cópia, por isso mudar de ramo ou editar o
repositório não mexe no torneio.

```bash
nohup caffeinate -is python experiments/2026-11-10-mm-vs-mcts-sizes/run.py > /dev/null 2>&1 &   # lançar ou retomar
tail -f experiments/2026-11-10-mm-vs-mcts-sizes/results/run.log                                  # progresso
python experiments/2026-11-10-mm-vs-mcts-sizes/report.py                                         # resultados até agora
touch experiments/2026-11-10-mm-vs-mcts-sizes/results/STOP                                       # parar com calma
```

Depois de reiniciar o computador, basta voltar a lançar: os jogos guardados não se repetem.

## Resultados

180 jogos (60 por tamanho), todos com o mesmo código. Correram de 10 nov 15:58 a 11 nov 00:21. Houve 20 jogos
interrompidos por suspensões, que foram repetidos, e nenhuma falha. Lugar médio (1 = ganhou, 6 = último), com IC 95%:

| | 32² | 48² | 64² | todos (180) |
|---|---|---|---|---|
| `mm_fill` | 3,79 | 3,57 | 3,80 | 3,72 [3,47; 3,96] |
| `mm_ordering` | 3,48 | 3,88 | **2,84** | 3,40 [3,15; 3,66] |
| MCTS `net0` | 3,51 | **2,96** | 3,43 | 3,30 [3,07; 3,52] |
| MCTS `net1` | **3,17** | 3,41 | 2,99 | **3,19** [2,94; 3,44] |
| MCTS `net2` | 3,29 | 3,52 | 3,65 | 3,49 [3,24; 3,73] |
| MCTS sem rede | 3,77 | 3,67 | 4,28 | 3,91 [3,66; 4,15] |

Emparelhado no mesmo jogo, a tabela mostra o lugar do outro menos o do minimax. Um valor positivo quer dizer que o
minimax acabou à frente. Entre parênteses retos está o IC 95% nos 180 jogos.

| | `mm_fill` | `mm_ordering` |
|---|---|---|
| contra `mm_ordering` / `mm_fill` | −0,32 [−0,70; +0,08] | +0,32 [−0,08; +0,70] |
| contra MCTS `net0` | −0,42 [−0,77; −0,07] | −0,10 [−0,50; +0,28] |
| contra MCTS `net1` | −0,53 [−0,93; −0,12] | −0,21 [−0,60; +0,16] |
| contra MCTS `net2` | −0,23 [−0,61; +0,14] | +0,09 [−0,32; +0,48] |
| contra MCTS sem rede | +0,19 [−0,20; +0,58] | +0,51 [+0,10; +0,88] |

- **O minimax está ao nível do MCTS com rede.** O `mm_ordering` não se distingue dos três MCTS com rede e fica à frente
  do MCTS sem rede. O `mm_fill` fica atrás do `net0` e do `net1`. A melhor rede no conjunto continua a ser a `net1`.
- **`mm_ordering` contra `mm_fill`: depende do tamanho.** Nos 180 jogos o `mm_ordering` fica 0,32 lugares à frente,
  mas o intervalo ainda toca o zero. Em 32² fica +0,32 [−0,41; +1,02], em 48² −0,32 [−0,97; +0,30] e em 64²
  +0,96 [+0,30; +1,62] (40 contra 20). Em 64² a diferença é clara, e é o tamanho mais próximo do torneio. Junta-se aos
  −0,36 contra os `greedy_space` no 128². Com três tamanhos e várias comparações, não se pode dar a ordenação como
  melhor nem como pior. Fica a vantagem medida: chega mais fundo com o mesmo valor.
- **Em 64² quase todo o jogo é enchimento.** O minimax joga em 0,3 ms a meio do jogo (p50), porque cedo fica isolado e
  passa a encher. Em 32² e 48² gasta os 0,75 s em quase todas as jogadas.
- **Incidentes.** Só os MCTS os tiveram: 79, 69 e 71 jogadas acima de 1 s com rede e 4 sem rede, cerca de 0,13% das
  jogadas de cada um. Essas jogadas foram para a frente, por isso, se alguma coisa, prejudicam ligeiramente os MCTS.
  O minimax nunca passou de 769 ms.

`python experiments/2026-11-10-mm-vs-mcts-sizes/report.py` dá as tabelas completas por tamanho.

## Ficheiros

- `game.py`: um jogo, guardado no formato do `tron.evaluate` só se não houve suspensão.
- `run.py`: a fila de jogos, 6 de cada vez, retomável.
- `report.py`: a tabela por tamanho e cada minimax contra os outros lugares.
- `results/<tamanho>/seed_*.json`: os jogos; `results/run.log`: o que aconteceu.
