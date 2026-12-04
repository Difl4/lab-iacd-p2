# A margem: corrigir a procura por simular adversários mais fracos do que os reais (24–25 Nov)

**A ideia (24 Nov).** O nosso agente fechava-se cedo e defendia. A teoria: a procura move os adversários simulados com
uma tabela (P(seguir em frente | jogada anterior, jogadas livres, parede à frente)), muito mais fraca do que a procura
deles. Nas linhas da procura o adversário "falha" a jogada que nos cortaria, por isso a folha conta-nos células que um
adversário real tomaria: a procura é otimista e não vê o espaço a fechar-se. A correção proposta foi uma **margem**:
na folha, contar cada adversário alguns passos mais perto de cada célula. Quantos passos? Medir, e talvez conforme a
posição e a profundidade.

**Resposta: medida, não ajudou.** O viés existe e mede-se bem (~0,45 passos por turno simulado, muito maior no fim do
jogo); mas nenhuma versão da margem ganhou ao `sharp` em partidas, e a regra de paragem, fixada antes, terminou a linha
a 25 Nov. Nenhuma entrou no agente.

## 1. Quanto ficam para trás os adversários da tabela (`measure.py`, `analyse.py`)

`measure.py` toma um turno em cada 10 das 52 partidas oficiais em que jogámos (9–24 Nov, 5 416 posições) e constrói o
tabuleiro d turnos depois duas vezes: com as jogadas reais de todos, e com as nossas jogadas reais e os adversários
sorteados da tabela (32 sorteios). `analyse.py` encontra a margem, em passos, que faz os tabuleiros da tabela darem-nos
tantas células como o real (a nossa distância + margem contra a do adversário mais próximo), com intervalos de 95%
por partida.

| turnos à frente | 1 | 3 | 5 | 7 | 10 | 12 | 14 | 16 | 18 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| margem (passos) | 0,30 | 1,05 | 2,02 | 2,83 | 4,48 | 5,43 | 6,17 | 6,92 | 8,01 | 9,04 |
| intervalo 95% | 0,17–0,49 | 0,76–1,47 | 1,58–2,52 | 2,38–3,58 | 3,48–5,86 | 4,35–7,13 | 4,74–7,98 | 5,42–8,75 | 6,38–10,20 | 7,50–11,61 |
| células a mais para nós | 4 | 13 | 25 | 36 | 54 | 64 | 72 | 81 | 91 | 100 |

Cerca de 0,45 passos por turno, em linha reta, igual com o adversário mais próximo a menos de 20 células ou mais longe
(12–20 turnos: 5,1–9,0 contra 5,7–9,1 passos). Varia com a equipa mais próxima (10 turnos: 2,9–3,1 para expired, carreta e
tron-labs, 7,6 para MCP e 8,9 para MotoGPt; intervalos largos) e cresceu (10 turnos: 3,62 em 9–13 Nov, 5,47 em 16–24
Nov): as equipas melhoraram. Tudo em `results/margin_d20.txt` (`DEPTHS="1 3 5 7 10 12 14 16 18 20" python analyse.py
d20_part_*.npz`). Ao orçamento do torneio (1,5 s), a maioria das folhas fica 10–15 turnos abaixo da raiz.

Um modelo barato da direção dos adversários tira só ~15% deste viés (10 turnos: 4,48 → 3,86): ver
[`2026-11-24-opponent-direction`](../2026-11-24-opponent-direction).

## 2. As linhas da própria procura (`MARGIN_OURS=search`, `table.py`)

Os 0,45 por turno foram medidos com as **nossas** jogadas reais. Dentro da procura as nossas jogadas são as da árvore,
mais fracas lá em baixo. Jogando-nos como a procura joga (o `sharp` procura a posição ao orçamento do torneio; cada
linha toma a nossa jogada em proporção às visitas e acaba onde a árvore acaba), 627 posições das 52 partidas (um turno
em cada 30; sem as posições em que estamos fechados ou sozinhos):

| turnos à frente | 3 | 5 | 10 | 15 |
|---|---|---|---|---|
| turno < 120 | 0,04 [−0,27; 0,47] | 0,38 [−0,27; 1,12] | 1,42 [0,55; 2,40] | 2,47 [1,01; 4,00] |
| turno 120–239 | 0,96 [0,26; 1,92] | 1,16 [0,25; 2,18] | 3,28 [2,20; 4,58] | 6,60 [4,82; 8,61] |
| turno ≥ 240 | 2,56 [1,15; 4,68] | 4,55 [2,31; 9,09] | 9,79 [4,79; 17,69] | 14,20 [8,15; 21,89] |

As linhas da procura são otimistas, pouco na abertura e muito no fim. `table.py` faz disto uma tabela (uma linha por
fase, profundidades 0–20, não decrescente). No fim do jogo, porém, 89% do nosso território já está fora do alcance de
qualquer adversário: a margem tardia mede sobretudo um artefacto, não cortes possíveis. Por isso a última versão usa o
**contacto** (quanto do nosso território um adversário ainda alcança) em vez da fase. Numa validação emparelhada em
metades das posições (60 metades), o contacto foi o melhor critério e a fase o pior; a distância não acrescentou nada.

(Os números desta secção são da medição de 24 Nov; não foram recalculados para este relatório. Os da secção 1, os
resultados das partidas e os fechos foram, a 3 Dez, a partir dos ficheiros guardados.)

## 3. As versões e as partidas

Todas são o `sharp` com outra folha (`agents/mcts/margin.py`, na `margin_agent.patch`). Diferença por partida: lugar
médio do `sharp` − lugar médio da versão (> 0 = a versão à frente), intervalo de 95% normal sobre as partidas.

| partida | lugares | versão | partidas | `sharp` − versão | à frente |
|---|---|---|---|---|---|
| 1.ª (`margin_match`) | 8 `sharp` + 8 margem | margem fixa de 2 passos | 15 (parada) | −0,07 [−1,33; +1,18] | 9 de 15 |
| 2.ª (`mixed_match`) | 4 + 4 + 8 outros agentes | 0,45 passos por turno simulado, até 20 | 48 | +0,47 [−0,28; +1,22] | 27 de 48 |
| 3.ª (`three_match`) | 3 + 3 + 3 + 7 outros | tabela por fase | 14 (parada) | −1,04 [−3,16; +1,09] | 4 de 14 |
| | | 0,45 por turno (a da 2.ª) | 14 | +0,54 [−2,25; +3,32] | 7 de 14 |
| 4.ª (`cp_match`) | 3 + 3 + 3 + 7 outros | tabela por contacto | 14 (parada) | −0,81 [−2,97; +1,35] | 7 de 14 |
| | | sem margem sem contacto; com contacto, a linha da fase | 14 | −0,95 [−2,99; +1,09] | 4 de 14 |

Os outros agentes são `mm_table`, `mm_brs_table`, `greedy_space` e `voronoi_greedy`. A 1.ª partida, só com as duas
versões nossas, foi parada por não poder mostrar o efeito: a margem corrige o otimismo contra adversários **mais
fortes** do que a tabela, e ali os adversários eram cópias de nós. A 2.ª jogou a 4 000 iterações por jogada, com a
margem a 0,964 delas (o custo medido da folha).

**Regra de paragem** (escrita antes dos resultados da 4.ª): a linha da margem continuava só se uma versão ganhasse ao
`sharp` com o intervalo a excluir o zero. Nenhuma ganhou; a melhor (0,45 por turno, 48 partidas) ficou em +0,47, dentro
do ruído, e as tabelas medidas com cuidado jogaram pior. A tabela por fase calibra bem (uma passagem de verificação com
ela já em uso não deixa viés), mas joga pior: corrigir o valor médio das folhas não corrige a escolha da jogada.

**Fechar-se** (`collapse.py`, `results/collapse.txt`: um lugar "fecha-se" quando a sua parte justa de Voronoi chega a
≥ 1,0 entre os turnos 50 e 125 e cai ≥ 0,6 até aos turnos 200–300):

| partida | `sharp` | margem | outra versão |
|---|---|---|---|
| 1.ª | 29% (120 lugares) | 26% (fixa, 2 passos) | |
| 2.ª | 53% (192) | 49% (0,45 por turno) | |
| 3.ª | 38% (42) | 43% (tabela por fase) | 43% (0,45 por turno) |
| 4.ª | 48% (42) | 48% (contacto) | 50% (fase com contacto) |

A margem não mudou a frequência com que nos fechamos. Nas partidas com outros agentes (2.ª a 4.ª), um MCTS que se
fecha acaba ~2–4 lugares abaixo de um que não se fecha; na 1.ª (só cópias nossas) a diferença quase desaparece
(8,7 contra 8,4), o que mostra como um campo de cópias esconde este problema.

**A jogada muda?** Em 509 posições oficiais, a jogada da versão por fase diferia da do `sharp` em 21,2% das vezes,
contra 9,0% entre duas sementes do próprio `sharp`: a margem muda as jogadas, só não as melhora.

## Porque parou, e o que ficou

O viés é real, mas é uma média: nas posições que importam (um adversário pode cortar-nos) a correção certa depende de
**qual** corte ele encontra, e a margem só aproxima todos os adversários por igual. As ideias seguintes (25 Nov) foram
detetar o fecho diretamente (um detetor de "colapso" a partir de factos baratos e de mapas da CNN; AUC 0,70–0,75, sem
chegar ao nível fixado) e prever os caminhos dos adversários (a cabeça de trilhos da CNN), que acabou por entrar no
agente como mapas que guiam os adversários simulados.

## Ficheiros

| ficheiro | o que é |
|---|---|
| `measure.py`, `analyse.py` | a medição da margem nas partidas oficiais (secção 1; `MARGIN_OURS=search` para a secção 2) |
| `table.py` | a tabela de margens a partir das medições |
| `matches.py`, `collapse.py` | o resultado das partidas e a contagem dos fechos (`results/`) |
| `results/margin_d20.txt` | a saída de `analyse.py` nas medições até 20 turnos (secção 1, também por distância, data e equipa) |
| `margin_agent.patch` | os 10 commits da margem (folha, tabelas, agentes, testes), sobre `b185105` do `main`: `git am margin_agent.patch` |

```bash
python measure.py TRANSCRIPTS.zip OUT.npz [amostras parte partes]     # MARGIN_D=20 para 20 turnos à frente
python analyse.py OUT*.npz
```

As partidas (`margin_match`, `mixed_match`, `three_match`, `cp_match`) não estão no repositório.
