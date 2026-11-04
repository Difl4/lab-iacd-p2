# Salas e solver de enchimento

Análise completa, com figuras e um leitor passo a passo: [`report.html`](report.html) (abrir no browser
a partir do clone; o GitLab mostra o HTML como código).

**Pergunta.** Que forma têm as regiões isoladas, quão perto do ótimo as enche um solver simples, e quanto
isso muda a classificação?

**Fonte.** 10 jogos com seed, 14 riders (10 `greedy_space` + 4 `safe_random`): 96 regiões, uma por rider
no primeiro turno em que fica isolado. São agentes fracos; os números descrevem estes jogos.

```bash
python harvest.py && python fill.py && python report.py
python tree_lookahead.py         # antevisão avaliada pela árvore de salas (~minutos)
python rank_effect.py            # efeito na classificação
python depth_sweep.py            # profundidade da antevisão
python harvest.py 10 17 greedy   # variante: 17 greedy_space
python harvest.py 10 14 wander   # variante: metade a vaguear (wander.py), para o exemplo da secção 6
python window_proof.py           # uma janela à volta da cabeça não chega (secção 7)
```

## Resultados

- 57% de cada jogo (mediana; 1–75%) depois de todos isolados.
- Até 80 células: o ótimo, provado por branch and bound, é igual ao limite das cores em 36 de 38 regiões
  (nas outras duas: 10 de 16 e 68 de 72).
- A partir de 81 células: em mediana uma só sala, sem estrangulamentos. Salas com buracos em 12 de 96.
- Heurística simples (melhor limite; em empate, encostar à parede): ótima provada em 72 de 96 (no limite
  das cores, ou igual ao ótimo provado).
- A olhar 2 jogadas à frente (~1 ms por jogada): ótima provada em 73 de 96; falta até ao limite de 1414
  células, contra 3241. O pior caso da heurística simples (perde 683 de 1376 células ao entrar numa
  passagem no passo 1) passa a 1373.
- **Antevisão avaliada pelo limite da árvore de salas** (`tree_bound.py`, `tree_lookahead.py`): nas 86
  regiões até 2000 células, a falta até ao limite desce de 749 para 63 células; melhor em 15, pior em 0;
  ~1,2 ms por jogada. A antevisão com o limite das cores recusava sacrificar becos que já estavam perdidos.
- Perda face ao limite em regiões simples / irregulares (estrangulamentos, várias salas ou buracos):
  `greedy_space` 5,1% / 26,8%; antevisão pelo limite das cores 0% / 3,1%; pela árvore de salas 0% / 0,2%.
- Branch and bound com ~0,5 s por região (`fill.py`): a prova termina em 37 de 38 regiões até 80 células,
  15 de 16 até 500, 20 de 32 até 2000, 0 de 10 acima. Quando termina, nunca fica atrás da antevisão;
  quando o tempo acaba, o caminho encontrado é pior em 17 de 24. Regra: seguir a prova quando termina,
  senão a antevisão.
- **Classificação** (69 riders `greedy_space` isolados que morreram, outros iguais): +0,18 lugares em
  média com a antevisão (IC 95% +0,05 a +0,33; 9% ganham ≥ 1 lugar, nenhum perde). Um enchimento perfeito
  dá exatamente o mesmo.
- Profundidade 1–5 nas 24 regiões abaixo do limite: falta total mínima na profundidade 2–4 (1414–1450
  células), 1861 na 5; em 12 de 24 regiões mais fundo chegou a piorar.
- 17 `greedy_space`: 116 regiões, mediana 422 células; as de 100+ células ficam em mediana a 0,95 da parte
  igual (células livres ÷ riders vivos), 80% entre 0,32 e 2,41.

## Porquê um solver no fim do jogo

- **Provado:** nenhum método rápido acerta em todas as regiões (caminho mais longo em grelhas: NP-difícil),
  mas o solver sabe quando acertou. Uma rede que só vê uma janela à volta da cabeça (de qualquer tamanho que
  não mostre a região inteira) não consegue encher bem todas as regiões: `window_proof.py` constrói, para
  janelas de 15, 31 e 63, duas regiões com a mesma janela (verificado) e o melhor caminho em sentidos opostos
  (514–538 células; o lado errado dá no máximo 18–42).
- **Por testar:** se uma rede com informação global enche tão bem como o solver (treiná-la e correr nestas
  regiões); se entradas com o tabuleiro todo (janela enorme, mapa reduzido) escapam ao argumento da janela; se o efeito na classificação cresce entre agentes bons; se o enchimento no treino muda as
  formas que a rede prefere.

## Consequências para o treino

O enchimento faz parte do ambiente do treino. Treinar com o melhor enchimento disponível e com o mesmo com
que o agente joga; ao parar o self-play na separação, calcular o resultado com o enchimento real, não com o
limite das cores. Para confirmar: a mesma rede treinada com um enchimento fraco e com o bom.

## Limites

Agentes fracos e 10 jogos. Riders vivos no fim do jogo ficam fora das contas do agente. Abaixo do limite
das cores não quer dizer abaixo do ótimo. O ótimo só está provado até 80 células.
