# AlphaZero em 32×32 com 4 riders (parado)

**Pergunta:** uma rede de tabuleiro inteiro treinada só por self-play (AlphaZero: procura + rede, sem território
nem nenhuma heurística) aprende a jogar bem? O plano é crescer por fases: **32×32 com 4 riders → 64×64 com 4
riders → 128×128 com 16 riders**, cada fase a começar da rede da anterior.

**Estado:** parado. A melhor rede é a v140 do run6. As versões seguintes, treinadas quase só em 64×64, pioraram
em 32×32 (+0,74 [+0,38; +1,09] lugares) e o run foi parado. Contra o MCTS de então (800 iterações): igual em
32×32 (+0,006 [−0,24; +0,24], 80 partidas), 0,71 lugares atrás em 64×64 (+0,71 [+0,28; +1,09], 40 partidas).
Nada disto entrou no agente do torneio. O custo medido em 128×128 com 16 riders e o caminho para continuar estão
em `2026-12-04-future-work`.

## Como funciona

- **O jogo** (`game.py`): as regras do motor (`tron.optimized.rules`) e mais uma: um rider cuja região já nenhum
  adversário vivo alcança fica **isolado** e sai da simulação, com a morte marcada para o turno em que o nosso
  enchimento acabaria. O lugar de cada rider vai de 1 (sobrevive a todos) a 0 (morre primeiro).
- **A rede** (`net.py`): tabuleiro inteiro, centrado em cada rider. A usada é a `ms` com c = 64 e profundidade 2
  (multi-escala, 329 mil pesos): política (3 jogadas) + valor (o lugar final). No treino, uma cabeça auxiliar de
  posse (de quem fica cada célula, como no KataGo) com peso 0,5; a procura não a lê.
- **Self-play** (`selfplay.py`): MCTS com a rede, 128 partidas em paralelo por GPU. 75% das jogadas são procuras
  rápidas de 32 simulações e 25% são procuras completas de 192 (só estas treinam a política). Ruído de Dirichlet
  com alfa 4.
- **Treino** (`train.py`): janela das últimas partidas, cada posição vista ~4 vezes. Uma versão nova a cada 500
  passos.
- **Promoção** (`promote.py` + `h2h.py`): a cada 20 versões, a mais nova joga 80 partidas (40 sementes, lugares
  trocados) contra a melhor, a 64 simulações. Passa a ser a melhor a não ser que seja **claramente pior** (o
  intervalo de 95% todo acima de 0). Cada nova melhor joga também 40 partidas contra uma rede fixa (a âncora), para
  ver o progresso acumulado.

## Resultados

Diferença de lugar (negativo = a rede nova fica à frente), média com intervalo de 95% por bootstrap das sementes.

### Fase A: que rede usar (treino offline nas partidas do run4)

Correlação do valor com o lugar final (32×32 em partidas não vistas / 128×128 sem treino nenhum nele):

| rede | 32×32 | 128×128 | pesos |
|---|---|---|---|
| `res` (a do run4) | 0,34 | 0,06–0,09 | 87 mil |
| `ms` c32 | 0,35 | 0,09–0,10 | 50 mil |
| **`ms` c64** | **0,39** | 0,09–0,15 | 329 mil |
| `dil` | 0,37 | 0,07–0,16 | — |

Em partidas, `ms` c64 contra `res`: −0,81 [−1,07; −0,55] e −0,54 [−0,76; −0,32] (duas sementes). Ficou a `ms` c64.

### run4 (rede `res`, parado na versão 161)

Contra a âncora (a 1.ª rede do run2): v101 −0,78, v121 −1,06, v141 **−1,03 [−1,28; −0,76]**. A melhor foi a v141.
Lição: as subidas vieram todas com 192 simulações nas procuras completas; passar a 800 tornou cada versão 3–5×
mais lenta sem ganho medido, por isso o run6 voltou às 192.

### run6 (rede `ms` c64, a partir da fase A)

| porta | nova − melhor | promovida | melhor − run4 v141 (âncora) |
|---|---|---|---|
| v20 contra v0 | −0,11 [−0,35; +0,11] | sim | +0,39 [−0,14; +0,83] |
| v40 contra v20 | +0,03 [−0,27; +0,34] | sim | **−0,65 [−1,05; −0,23]** |
| v60 contra v40 | −0,16 [−0,48; +0,17] | sim | **−0,68 [−1,03; −0,31]** |
| v80 contra v60 | −0,23 [−0,51; +0,05] | sim | **−0,59 [−0,98; −0,20]** |
| v100 contra v80 | — | sim | a correr |

- A v40 já é claramente melhor do que a melhor rede do run4, ao fim de 20% das versões.
- Cada porta de 20 versões, sozinha, não se separa; a âncora mostra o ganho acumulado, e desde a v40 está perto do
  seu teto (com 2 lugares cada em 4, a diferença não tem muito mais para onde ir). Uma âncora mais recente medirá
  melhor daqui para a frente.

### Uma cabeça que prevê onde o rider vai estar (fut15) — não entra

Treinada ao lado, com os mesmos lotes, contra um controlo igual ao run6 (`train_multi.py`, peso 0,15):
v20 +0,09 [−0,30; +0,47], v40 −0,36 [−0,66; −0,05], v60 −0,07 [−0,33; +0,20]; juntando as 240 partidas
−0,12 [−0,30; +0,07]. O valor em partidas não vistas era melhor na v8 (0,35 contra 0,29), mas em jogo o efeito,
se existe, é pequeno. Parado na v84.

## Ficheiros

- Código: `game.py`, `net.py`, `selfplay.py`, `train.py`, `train_multi.py` (vários treinos com os mesmos lotes),
  `promote.py`, `h2h.py`, `gate.py`, `xfer_check.py` (correlação do valor em partidas guardadas), `az_agent.py`, e
  os `check_*.py` (verificações do jogo, do enchimento, da simetria e da cabeça de posse). `noise.py`: o ruído.
- `scripts/`: como os runs foram lançados nos nossos dois PCs (caminhos dessas máquinas; servem de receita).
- `nets/`: `run6_v100.pt` (a melhor do run6 agora), `run4_v141.pt` (a melhor do run4, a âncora do run6), as
  melhores dos runs anteriores (`run2_v31.pt`, `run3_v21.pt`) e as oito redes da fase A, duas sementes de cada
  arquitetura (`stageA_<res|ms32|ms64|dil>_s<0|1>_v15.pt`; a `stageA_ms64_s0_v15.pt` é o início do run6). Abrem-se
  com `net.make_net` a partir do `cfg` guardado em cada ficheiro.
- `results/`: os registos do treino, das portas e da âncora (`run4/`, `run6/`), as comparações da fut15, a
  correlação do valor em partidas não vistas e a avaliação da fase A.
- `games/`: todas as partidas das portas e da âncora (run4, run6) e os confrontos da fase A, com as jogadas. As
  partidas de self-play (~300 MB) ficam fora do repositório.

## Correr

Precisa de PyTorch com CUDA e Numba. Uma porta entre duas redes, por exemplo:

```bash
python experiments/2026-11-14-alphazero/h2h.py experiments/2026-11-14-alphazero/nets/run6_v100.pt \
    experiments/2026-11-14-alphazero/nets/run4_v141.pt /tmp/h2h --seeds 20
```

Um run do zero: `scripts/run6_launch.sh` mostra os comandos de self-play, treino e promoção.
