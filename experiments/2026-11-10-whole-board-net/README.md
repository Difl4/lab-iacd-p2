# A primeira rede de tabuleiro inteiro (10–11 Nov)

**Pergunta.** Uma rede que vê o tabuleiro inteiro, com a primeira camada somada sobre as células ocupadas (como
as redes NNUE do xadrez, barata de atualizar jogada a jogada), escolhe melhor do que a rede da janela 15×15?

**Resposta: com a mesma vista, empata.** Restrita ao raio 7, empata com a rede da janela no conjunto de
referência (difíceis 0,345 contra 0,368: −0,023 [−0,084; +0,035]; ao acaso 0,750 contra 0,760). A arquitetura não
perde nada; um ganho teria de vir do tabuleiro distante. A ideia seguiu por dois caminhos: a rede só na raiz com uma periferia grosseira (a MLP foveada,
`2026-11-13-foveated-mlp`, hoje no agente) e o self-play puro (`2026-11-14-alphazero`).

## Ficheiros

- `samples.py`: o índice das amostras (cada procura das gerações, ligada à sua partida no arquivo).
- `train.py`: o treino (planos esparsos no referencial do rider, a primeira camada somada, cabeças de jogada,
  valor e, opcionalmente, o território a 10/30/100 turnos).
- `compare_ref.py`: a jogada da rede contra a do agente do torneio nas 150 posições de `2026-11-10-window-size`.
