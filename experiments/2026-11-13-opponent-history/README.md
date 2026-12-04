# A história de cada adversário (13–14 Nov)

**Pergunta.** A procura move os adversários simulados por uma tabela de P(em frente) que só olha para a jogada
anterior (`2026-11-12-opponent-model`). Olhar para mais história (quantas retas seguidas, o lado da última
viragem) ou contar o que **este** adversário já fez nesta partida prevê melhor as jogadas, e joga melhor?

**Resposta: prevê um pouco melhor, mas nas partidas não se separou da tabela.**

- **Escada de contextos** (`history.py`): cada degrau junta um contexto (retas seguidas, lado da última viragem,
  a viragem anterior, as paredes dos lados), medido pela log-verosimilhança da jogada feita em partidas de outros
  dias. Custo na procura: 1,04× o da tabela (190–202 µs por 800 iterações).
- **Contagem por adversário** (`counting.py`): corrigir a tabela com as jogadas deste rider até agora. Prevê melhor;
  na arena de 50 partidas contra a tabela, −0,01 [−1,33; +1,30] lugares: nada se separou.
- A arena dos degraus (`arena.sh`, 800 iterações por jogada, só o modelo dos adversários muda) foi parada antes de
  uma leitura final, quando a máquina passou a outras experiências.

O agente submetido usa a tabela simples (`straight_staff_open.json`).

## Ficheiros

`history.py`, `counting.py` e `arena.sh`. As tabelas ajustadas estão em `agents/mcts/weights/`, e o ajuste em
`agents/mcts/train/ladder.py`.
