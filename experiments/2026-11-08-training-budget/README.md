# Quanta procura deve ter uma jogada de treino

Tabelas e um exemplo: [`report.html`](report.html).

**Pergunta.** As partidas de treino usam 800 iterações por jogada; o agente do torneio usa ~1 s em 8 árvores. Mais
procura no treino muda a jogada que a rede aprende a imitar?

**Método.** Posições disputadas de partidas guardadas, em todas as fases do jogo; cada uma procurada como no
autojogo com o número de iterações fixo (4 sementes) e comparada com referências: a procura com rede a 50 000
iterações (2 sementes; a concordância dela consigo própria é o teto), a procura sem rede a 50 000, e o agente do
torneio tal como joga.

## Resultados

- Na abertura, 800 iterações ficam abaixo do teto (0,856 contra 0,883); 1 600 já o atingem. No meio do jogo a
  diferença é menor.
- A procura com rede e a procura sem rede concordam só 0,614: a referência com rede partilha os enviesamentos da
  rede. O agente do torneio concorda 0,896 com a de rede e 0,624 com a sem rede.
- Com o agente do torneio como referência, mais procura concorda mais: ~0,90 (1 600), 0,915 (3 200), 0,938
  (4 × 1 600), 0,946 (8 × 1 600). Muitas árvores rasas são consistentes mas concordam menos (8 × 200: 0,871).
- Isto diz que os alvos mudam; se a rede joga melhor decide-se em partidas (`experiments/2026-11-09-gen3-recipe`).

## Ficheiros

- `budget.py` (posições e procura), `compet.py` (o agente do torneio), `laptop-078-label-splits.sh` (as divisões
  em árvores, como correu; o script `splits.py` perdeu-se numa pasta temporária).
- `results/`: a jogada escolhida em cada posição, orçamento e semente.
