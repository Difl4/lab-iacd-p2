# Prever o território

Explicação completa, com uma partida de teste animada: [`report.html`](report.html).

**Pergunta.** A procura avalia cada folha pelo território de agora (células de Voronoi). Uma rede consegue prever
quem vai ficar com que parte do tabuleiro (daqui a 10, 30, 100, 300 turnos e no fim), e com isso ordenar melhor os
riders, sobretudo na abertura?

**Método.** 300 partidas do ciclo e 64 do torneio interno, uma posição a cada 20 turnos; teste = sementes divisíveis
por 10. Uma rede convolucional partilhada por todos os riders, no referencial do tabuleiro, que começa no território
de agora e o corrige. Três corridas válidas: 32² e duas variantes de 128² (duas corridas de ensaio, de 64² e 128², só
tinham 1 partida de teste e não contam).

## Resultados (30 partidas de teste do ciclo)

- **Ordenar os riders na abertura:** +0,013 (32²), +0,019 e +0,021 (128²) de pares bem ordenados sobre o território
  de agora, com intervalos acima de 0. Nas 6 partidas do torneio interno, quase tudo dentro do ruído.
- **Colapsos em 30 turnos:** AUC 0,809 (128², perda no total) contra 0,782 do território de agora; a 10 turnos,
  empate.
- **O mapa não é melhor:** onde ficam as células de cada rider, a previsão fica ao nível do território de agora
  (sobreposição com o real 0,08–0,12 contra 0,10–0,12) e prevê para todos quantidades parecidas (600–700 células,
  contra 250–940 reais).
- **Custo:** 1,7–2,1 s por posição a 128², contra ~0,2 ms por folha da procura. Em pausa.

## Ficheiros

- `p1data.py`, `p1train.py`, `p1score.py`; `early.py`, `early_score.py` (variáveis da abertura).
- `results/gate_scores.txt` (a tabela completa), `results/*.eval.json.gz` (as previsões nas posições de teste),
  `results/*.log`. As redes: `data/nets/forecast/`. `python report.py` regenera o relatório.
