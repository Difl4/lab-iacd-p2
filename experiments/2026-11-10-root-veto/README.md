# Uma verificação na raiz contra fechar-se a si próprio

**Pergunta.** Nos dias 1 e 2 do torneio, várias derrotas começaram com o nosso rider a fechar-se numa região pequena.
Uma verificação barata na raiz (uma vez por jogada) evita jogadas que nos cortam o espaço?

**A verificação.** Para cada uma das três jogadas: quantas células ainda alcançamos depois dela (a nossa célula
nova acrescentada, mais nada mexido). Uma jogada **corta** se deixa menos de uma fração (0,5 ou 0,7) do que a melhor
alternativa deixa. Duas versões:

- **Rígida (veto):** a procura corre como hoje; se a jogada escolhida corta, joga-se a que deixa mais espaço.
- **Suave (na procura):** antes de procurar, as jogadas que cortam começam com menos probabilidade a priori na raiz
  (× 0,5 ou × 0,2); a procura ainda as pode escolher se as achar melhores.

## Resultados

Três conjuntos: os fechos do nosso agente nos dias 1 e 2 (7); os erros confirmados do detetor de erros (40 posições
decisivas onde um jogador forte escapou; `../2026-11-08-mistake-finder`); as 150 posições disputadas da experiência da
janela, com a jogada do agente do torneio (`../2026-11-10-window-size`).

| versão | erros corrigidos (de 40) | sempre a fuga do jogador forte | falsos alarmes (de 150) |
|---|---|---|---|
| rígida, 0,3 | 12 | sim | 0 |
| rígida, 0,5 | 15 | sim | 0 |
| rígida, 0,7 | **17** | sim | 0 |

Com a procura do agente do torneio (`net1`, 8 × 4 000 iterações):

| probabilidade a priori das jogadas que cortam | escapa (de 40) | joga a jogada do agente (de 150) |
|---|---|---|
| × 1 (a procura de hoje) | 14 | 148 |
| × 0,5 | 16 | 148 |
| × 0,2 | **19** | 148 |

- **Nos 7 fechos do torneio nenhuma versão muda nada:** no turno do fecho todas as alternativas já estavam fechadas
  ou eram piores. O erro veio antes (no detetor de erros, o turno decisivo fica em mediana 25 turnos antes do fecho).
- **As armadilhas lentas ficam por apanhar:** dos 40 erros, ~23 não cortam o espaço logo na jogada decisiva.
- **Quantas vezes dispara** (`fire_rate.py`, 723 969 jogadas disputadas das nossas sementes MCTS em 96 partidas): 0,5
  a 0,65 por 1 000 jogadas. Depois de disparar, 78% desses riders ficaram isolados nos 30 turnos seguintes e
  acabaram pior do que a média (lugar 8,7–9,0 contra ~8,2). É associação, não prova de que a jogada foi o erro.

## A seguir

1. **Partidas emparelhadas:** a versão suave (× 0,2) entra como 5.ª variante na execução combinada de 10 de novembro
   (`net1` + território + verificação, contra a `net1` + território).

### Mais informação global na procura (opções, por ordem de custo)

**Para nós, na raiz:**

- **O valor aprendido também na raiz (sem treino):** avaliar a posição depois de cada uma das nossas três jogadas com
  o valor aprendido (`agents/mcts/value.py`, tampões locais) e moldar com isso as probabilidades a priori da raiz. Usa
  todos os factos do valor (tampões, margens, os factos dos adversários), não só o espaço que sobra. 3 avaliações por
  jogada, < 1 ms. Primeira candidata para a próxima execução emparelhada.
- **Um modelo na raiz treinado (ideia do Tiago):** vê o estado global do tabuleiro (a janela + os factos do valor
  aprendido, nossos e dos adversários) e dá as probabilidades a priori da raiz em todas as jogadas. Treina-se a
  prever a jogada de uma procura forte (`../2026-11-10-window-size/reference.py` dá esses alvos, ~2 s por posição
  com 8 núcleos) e mede-se como aqui.
- **Mais tarde, uma CNN por rider na raiz:** um mapa de importância do tabuleiro visto por esse rider, e os k pontos
  que a rede pequena de cada nó olha em pormenor (`../2026-11-10-window-size`, "Para o futuro").

**Para os adversários simulados.** Hoje só vêem a sua janela 15×15 (a `net1` move os que estão a ≤ 7 células; os
outros jogam ao acaso entre as jogadas livres); o valor aprendido e a verificação servem só o nosso rider. Dar-lhes
informação global custa mais, porque se movem em cada passo de cada linha da procura, não uma vez por jogada:

- **Reaproveitar os factos do passo anterior:** quase de graça, um passo desatualizados.
- **Calcular os factos de cada adversário próximo uma vez na raiz** e mantê-los na árvore toda: barato, desatualizados
  à medida que a linha avança.
- **O modelo da raiz a prever também as jogadas deles:** calculado uma vez por jogada, para cada adversário próximo
  (em geral 0–3).

Faz sentido depois de o valor aprendido mostrar que ajuda o nosso rider: uma imagem mais realista de como os
adversários jogam torna a procura mais fiel.

## Ficheiros

`veto.py` (versão rígida, os três conjuntos), `root_prior.py` (versão suave), `fire_rate.py` (quantas vezes dispara);
`results/`: os números de cada um.
