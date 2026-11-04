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

### Profundidade da antevisão (`depth_sweep.py`)

As 24 regiões que a profundidade 2 deixa abaixo do limite, a profundidades 1–5 (e 6–8 até 600 células):

| profundidade | no limite | células em falta (total) | melhor das profundidades em | ms por jogada (mediana) |
|---|---|---|---|---|
| 1 | 0 | 3 231 | 6 | 0,3 |
| 2 | 0 | 1 414 | 6 | 0,8 |
| 3 | 0 | 1 450 | 13 | 1,9 |
| 4 | 1 | 1 423 | 17 | 4,8 |
| 5 | 1 | 1 861 | 16 | 11,9 |

- Nenhuma profundidade resolve tudo, e mais fundo **não é sempre melhor**: só em 12 de 24 regiões a
  profundidade nunca piorou (numa região de 3008 células: 2955 a profundidade 4, 2511 a 5). O ganho
  acaba na profundidade 3–4.
- Às vezes o limite é inatingível: na região de 16 células, todas as profundidades e a busca exaustiva
  dão 10.
- Fechar o resto pede outro método (branch and bound ou beam search com o limite, a refinar um plano
  ao longo das jogadas depois do isolamento) e um limite mais apertado.

### Jogos mais cheios (`python harvest.py 10 17 greedy`)

17 `greedy_space` iguais: 116 regiões, tamanho mediano 422 (90% abaixo de 1654), 64% de cada jogo depois
da separação, 14 112 células desperdiçadas. Dividindo cada região pela parte igual (células livres ÷
riders vivos no turno do isolamento, mediana 849): as regiões com 100+ células têm mediana 0,95 da parte
igual, 80% entre 0,32 e 2,41; 43 dos 116 riders ficam presos em menos de 100 células.

### Efeito na classificação (`rank_effect.py`)

Depois do isolamento ninguém interage: cada rider morre no turno do isolamento + células cheias + 1, e a
classificação é a ordem desses turnos. Para os 69 riders `greedy_space` isolados que morreram, a
classificação recalculada com outro enchimento, mantendo os outros:

| enchimento | ganho médio (lugares) | IC 95% | ganham ≥ 1 lugar |
|---|---|---|---|
| a olhar 2 jogadas à frente | +0,18 | +0,05 a +0,33 | 9% |
| perfeito (até ao limite) | +0,18 | +0,05 a +0,33 | 9% |

Com todos os outros a encher na perfeição, o mesmo (+0,18, 10%). **O enchimento perfeito não ganha nada
além da antevisão de 2 jogadas**: um planeador mais elaborado não muda nenhuma classificação aqui. O
efeito é pequeno porque os riders isolam-se em turnos e com regiões muito diferentes; entre agentes bons
(regiões perto da parte igual) as mortes ficam mais próximas e o efeito deve crescer. Medir de novo
quando houver agentes melhores.

## Limites

**Todas as regiões vêm de agentes fracos** (`greedy_space`, `safe_random`): as formas e os tamanhos que
os agentes bons vão criar ainda não se conhecem, e os números acima descrevem este campo, não o da
competição final. 10 jogos; riders vivos no fim ficam fora das contas do agente; o
limite das cores pode não ser atingível em salas com buracos. O que conta no fim é a classificação:
o próximo passo é um agente `greedy_space` + solver medido com `tron.evaluate`.
