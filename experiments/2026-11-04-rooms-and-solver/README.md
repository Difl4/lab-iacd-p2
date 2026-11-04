# Salas e solver de enchimento

**A análise completa, com figuras de regiões reais, está em [`report.html`](report.html)** (abrir no
browser a partir do clone; o GitLab mostra o HTML como código).

**Pergunta.** Quando um rider fica isolado, quanto se ganha com um bom solver de enchimento? Que forma
têm as regiões reais (salas, estrangulamentos, buracos), quão justo é o limite das cores
(`2 · min(a, b) + 1 se a > b`), e quão perto do ótimo chega uma heurística simples?

**Como.** `harvest.py` joga os 10 jogos com seed das experiências anteriores (14 riders: 10
`greedy_space` + 4 `safe_random`) e guarda cada rider no primeiro turno em que fica isolado (96
regiões): tamanho, salas e estrangulamentos (Tarjan, verificado contra força bruta em 58 regiões),
buracos, largura, limite das cores, quantas células o agente usou depois, e, até 80 células, o caminho
mais longo por busca exaustiva. `fill.py` corre uma heurística (melhor limite das cores na região
restante; em empate, encostar à parede) em todas, e a mesma a olhar 2 jogadas à frente
(`lookahead.py`). `report.py` escreve a página.

```bash
python harvest.py && python fill.py && python report.py
```

## Resultados

- **57%** de cada jogo (mediana; 1–75%) acontece depois de todos os riders estarem isolados.
- Regiões pequenas são corredores; o limite das cores é a resposta exata em 37 de 38 (busca exaustiva).
- Regiões grandes são **uma só sala larga** (8–45 células de largura): a decomposição em salas não as
  parte. Buracos em 12 de 96 regiões, quase todas grandes.
- A heurística é **ótima provada em 71 de 96** regiões. Nos 69 riders `greedy_space` isolados que
  morreram, o agente deixou **13 012** células por usar; a heurística, 1 941 (recupera 85%).
- O pior caso da heurística: duas salas ligadas por uma passagem de 4 células; no passo 1 entra na
  passagem (desempate "encostar à parede") e no passo 4 perde 683 de 1376 células. O `report.html`
  tem um **leitor passo a passo** deste caso.
- **A olhar 2 jogadas à frente** (`lookahead.py`, ~1 ms por jogada) usa 1373 dessa região; em todas, a
  falta até ao limite desce de 3 241 para 1 414 células (ótimo provado em 72), mas em 9 regiões grandes
  acaba umas células pior (no máximo 95). Corrige a passagem; não é o solver final.

## Limites

Tabuleiros de agentes simples; 10 jogos; riders vivos no fim ficam fora das contas do agente; o
limite das cores pode não ser atingível em salas com buracos. O que conta no fim é a classificação:
o próximo passo é um agente `greedy_space` + solver medido com `tron.evaluate`.
