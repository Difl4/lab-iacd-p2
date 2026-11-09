# Receita da geração 3

Explicação completa, com partidas animadas: [`report.html`](report.html) (abrir no browser a partir do clone; o
GitLab mostra o HTML como código).

**Pergunta.** Com que receita gerar as partidas de treino da geração 3 do ciclo de Expert Iteration
(`agents/mcts/README.md`): que rede gera, quanta procura por jogada, que tabuleiros, e se os rótulos do detetor de
erros entram no treino?

**Método.** Uma rede por alternativa, treinada com as mesmas definições (janela 15, MLP 256-128, 5 épocas, política
só de procuras com 800+ iterações). As redes jogam **na mesma partida** (17 riders, 128², 1 s por jogada, um núcleo
por lugar, `--stop-sealed`, jogadas guardadas), e compara-se o lugar médio por partida. Uma alternativa só substitui a
referência se o **limite inferior** do intervalo de 95% da diferença for > 0. As regras foram escritas antes dos
resultados.

## Resultados

- **Execução 1 (terminada, 68 partidas):** a igual custo, "800 em todas as jogadas" (A) fica. "Caps: 40% completas"
  (H1) é pior: −0,81 [−1,61; −0,01] lugares; "Caps: mais na abertura" (H2) −0,35 [−1,09; +0,39]; "Caps: 4 árvores
  × 400" (H3) +0,46 [−0,32; +1,25]. Só testou dividir o mesmo custo, não gastar mais.
- **Mais procura dá alvos melhores** (300 posições da abertura, `experiments/2026-11-08-training-budget`): a
  concordância com o agente do torneio sobe de ~0,90 (1 600 iterações) para 0,938 (4 × 1 600) e 0,946 (8 × 1 600).
- **Execução 3 (a decorrer):** "+ rótulos de fuga" (N1L) contra a mesma rede sem rótulos (N1R); provisório no
  relatório.

## Em fila (correm sozinhas, por esta ordem)

1. **Execução 4:** `net1`, N1R, N1L e N1LT (+ exemplos de fecho) na mesma partida, 48 partidas. Decide a rede
   geradora (`choose_generator.py`: a de maior média contra a `net1` com limite inferior > 0, senão a `net1`) e se
   os rótulos entram no ciclo (N1L ou N1LT contra N1R, limite inferior > 0).
2. **Fatorial**, gerado pela rede escolhida: "Mais partidas" (800 em todas, ~144 partidas) contra "Mais procura"
   (40% das jogadas com 4 árvores × 1 600, as outras com 800), cada um com e sem 25% de tabuleiros alternativos
   (pelo que cada um mediu de situações apertadas: 64² 40%, construtores quase fechado 20%, rastos reais 20%,
   96² 20%). Quatro redes, a mesma regra.

## Ficheiros

- `paired.sh`, `paired_report.py`: as partidas emparelhadas e a tabela de diferenças.
- `choose_generator.py`, `choose_split.py`: as regras de decisão. `arm_w.py`: o braço com riders fracos.
  `train_labels.sh`, `train_n1lt.sh`: as redes com rótulos.
- `jobs/`: os scripts exatamente como correram em cada máquina (`laptop-*`, `desktop-*`), com os caminhos delas.
- `results/run1`, `results/run3`: cada partida emparelhada (jogadas e tempos). `results/score_nets.txt`: a
  concordância de cada rede nas posições da abertura (o script que a calculou perdeu-se numa pasta temporária).
- `python report.py` regenera o relatório (os clipes das variantes precisam das partidas de treino, fora do
  repositório: `TRON_GAMES=pasta`).
