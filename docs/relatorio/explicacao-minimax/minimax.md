# O agente minimax para o Tron, passo a passo

As secções estão por ordem cronológica (a data de cada uma é a do código ou da experiência no repositório). Cada uma
diz **porquê** (o problema ou o resultado anterior que nos levou a tentar), a ideia, o resultado e as **fontes**. A
lista completa das fontes, com o ficheiro na pasta `Referencias Agentes Tron`, está no fim. Resumo (atualizado a
8 dez.):

| quando      | secções | o que se fez                                                                               |
| ----------- | ------- | ------------------------------------------------------------------------------------------ |
| 7–8 nov     | 1–7     | do minimax ao paranoico: alfa-beta, aprofundamento iterativo, Numba, perder tarde          |
| 9–12 nov    | 8–11    | todas as cabeças no território, enchimento final, ordenação, BRS (Beatriz)                 |
| 17 nov      | 12–15   | os adversários pela tabela, BRS com a tabela, max-n, ofensivo                              |
| 18 nov      | 16      | todas as versões no mesmo torneio: nenhuma se distingue a 0,25 s                           |
| 23 nov      | 17      | como perdem os minimax: fecham-se do lado pequeno                                          |
| 24 nov      | 18–21   | ofensivo corrigido, procura mais rápida, MP-Mix, jogadas simultâneas                       |
| 24–27 nov   | 22      | contra o MCTS submetido a 1 s, 16 riders                                                   |
| 1 dez       | —       | o ponto da situação e a lista do que faltava                                               |
| 2–5 dez     | 23–24   | correção para 16 riders, árvore de câmaras, fronteira até à parte justa (e contra o MCTS)  |
| 5–6 dez     | 25–27   | folha aprendida (DL e RL), rede dos adversários, jogadas simultâneas medidas               |
| 6–7 dez     | 28      | a procura repartida pelos núcleos (`mm_brs_par`)                                           |
| 8 dez       | —       | o que ficou da lista de 1 dez. e o que falta                                               |

**O fio condutor.** Até 12 nov. cada passo resolvia um defeito visível do anterior (mesma jogada com menos trabalho,
tempo por usar, derrotas todas iguais, adversários parados, becos no fim). De 17 a 24 nov. tentámos modelos dos
adversários e procuras diferentes (tabela, max-n, ofensivo, MP-Mix, jogadas simultâneas); como nada se distinguia
nos jogos (secção 16), fomos ver **como** se perde (secção 17): fechamo-nos do lado pequeno quando o tabuleiro se
parte. A partir daí tudo atacou ou a **avaliação** (câmaras, parte justa, folha aprendida) ou a **profundidade**
(procura mais rápida, vários núcleos), e por fim o **modelo dos adversários** com uma rede.

---

## 1. Minimax padrão — `agents/minimax/` (7 nov)

**Porquê começar aqui.** O Tron é um jogo de informação perfeita sem sorte, a família de jogos para que o minimax foi feito (AIMA, cap. 5). E o vencedor do Google AI Challenge de 2010, que era o Tron, usou um minimax com alfa-beta e uma avaliação por território (a1k0n). Era a base com fontes mais sólidas para depois melhorar passo a passo.

**Ideia.** Simular o futuro como uma árvore: eu (MAX) escolho a jogada com a nota mais alta e
assumo que o oponente (MIN) escolhe sempre a nota mais baixa para mim.

```
              eu (MAX)
        /        |        \
       A         B         C       ← vez do oponente (MIN)
     3 12 8    2 4 6    14 5 2     ← notas das posições finais
```

A vale min(3, 12, 8) = 3, B vale 2, C vale 2 → jogo **A**. C tem o 14, mas o oponente nunca me
deixa lá chegar.

**Nota de uma posição.** Não dá para ver até ao fim, por isso paramos a `DEPTH` rondas e damos uma
nota:

- alguém morreu: vitória `+1 000 000`, derrota `−1 000 000`, ambos mortos `0`;
- senão, **território**: células a que chego primeiro − células a que o oponente chega primeiro.

**Adaptações ao Tron.**

- Vários jogadores → jogamos só contra o **oponente mais próximo**; os outros contam como paredes.
- Jogadas simultâneas → cada ronda é: eu escolho, o oponente responde **já a saber** a minha jogada
  (pessimista para mim), e só então se joga o turno.

**Código.** `max_value` (máximo das minhas 3 jogadas) e `min_value` (mínimo das 3 respostas) chamam-se
uma à outra; `evaluate` dá a nota; `result` joga a ronda. `DEPTH = 1` (9 posições).

**Resultados.** Ver a tabela no fim da secção 7: não perde contra o `greedy_space` (10 vitórias, 10
empates).

**Fontes.**

- AIMA 4.ª ed., §5.2 e Figuras 5.2 e 5.3, págs. 302–305 do PDF: definição e algoritmo do minimax.
- AIMA, §5.3, pág. 315 do PDF: parar a uma profundidade e usar uma nota estimada.
- a1k0n, post-mortem, secção "Phase 3: minimax": nota por território; jogadas alternadas.
- Saffidine et al. 2012, §1 e §4: o minimax é para jogos à vez, o Tron é simultâneo.

---

## 2. Poda alfa-beta — `agents/mm_alphabeta/` (7 nov)

**Porquê.** O minimax da secção 1 avalia todas as posições, e com 1 ronda já gasta ~0,5 s no 128×128 em Python. Para ver mais fundo no mesmo tempo é preciso não avaliar o que não pode mudar a decisão, sem mudar a jogada.

**Ideia.** A mesma jogada que o minimax, mas sem avaliar o que não pode mudar a decisão. Na árvore
acima: A vale 3. Em B, a primeira resposta dá 2, logo B vale **no máximo 2** — pior do que A. As
outras respostas a B já não se avaliam.

**α e β.** α = o que eu já tenho garantido; β = o máximo que o oponente me deixa ter. No nó do
oponente, se o valor desce a ≤ α, para; no meu nó, se sobe a ≥ β, para.

**Código.** Igual ao minimax; só `max_value` e `min_value` passam a receber `alpha` e `beta`.

**Resultados.** O teste `tests/test_alphabeta.py` confirma a mesma jogada em 60 posições, com menos
posições avaliadas: −31% com 1 ronda, −67% com 2. Tempo no 128×128 (em Python): 0,55 s → 0,45 s.
Nos jogos, igual ao minimax (tabela no fim da secção 7).

**Fontes.** AIMA, §5.2.3, Figuras 5.5–5.7, págs. 308–311 do PDF; a1k0n, "Phase 3: minimax".

---

## 3. Ordenação de jogadas — experiência que não resultou (7 nov)

**Porquê.** O alfa-beta poupou 31–67% (secção 2), mas o AIMA mostra que, com a melhor jogada primeiro, poderia chegar ao dobro da profundidade. Valia a pena ver se uma regra barata chegava.

**Ideia.** O alfa-beta corta mais se vir primeiro a melhor jogada.

**Teste.** Regras baratas (jogadas que batem para o fim; preferir células com mais vizinhos livres)
pouparam só **1–5%** das posições. Não foi para o código: no Tron só o território distingue bem as
jogadas, e é precisamente a parte cara.

**O que as fontes indicam.** Ordenar pelo resultado de uma procura anterior, o que exige o
aprofundamento iterativo. Por isso trocámos a ordem dos passos.

**Fontes.** AIMA, §5.2.4, págs. 311–312 do PDF; Chess Programming Wiki, `Move_Ordering.html`,
introdução e "Standard techniques".

---

## 4. Aprofundamento iterativo com limite de tempo — `agents/mm_iterative/` (7 nov)

**Problema.** Com `DEPTH = 1` fixo, o agente vê sempre 1 ronda, mesmo quando havia tempo para mais
(tabuleiros pequenos, ou quando sobra pouco espaço livre).

**Ideia.** Procurar com 1 ronda, depois 2, depois 3… até acabar o tempo, e jogar a melhor jogada da
**última profundidade completa**. Se o tempo acaba a meio de uma profundidade, essa procura é
deitada fora.

**Não é desperdício?** As profundidades anteriores repetem trabalho, mas quase todo o custo está na
última: cada ronda multiplica as posições por até 9, por isso as anteriores juntas custam pouco.

**Como ficou.**

- Prazo de **0,75 s** por jogada (o torneio dá 1 s); o relógio é verificado antes de cada nota.
- A profundidade 1 corre sempre; se nem essa acabar, joga a primeira jogada que não bate.
- Para mais cedo se a jogada já está decidida (vitória ou derrota garantida).
- O agente deixa de ser determinístico: num computador mais rápido vê mais fundo.

**Resultados.** Ver a tabela no fim da secção 7: ganha todos ao `greedy_space`, mas ainda perde 3 em 20 contra o
alfa-beta de 1 ronda (e 2 contra o minimax).

**Problema encontrado.** Quando uma profundidade diz que todas as jogadas perdem (`−WIN`), o agente
fica com a primeira jogada dessa profundidade (`forward`) e deita fora a da profundidade anterior,
que podia aguentar mais tempo. Como a procura é pessimista, isto acontece muitas vezes. É o
candidato para o próximo passo.

**Fontes.**

- AIMA, §3.4.4, Figuras 3.12–3.13, págs. 182–184 do PDF: o aprofundamento iterativo e porque o
  trabalho repetido custa pouco.
- Chess Programming Wiki, `Iterative_Deepening.html` (introdução) e `Time_Management.html`
  (introdução): parar a iteração a meio e usar a jogada da anterior.
- a1k0n, post-mortem, "Phase 3: minimax": quando o tempo acaba, deitar fora a profundidade a meio.

---

## 5. Numba — todos os agentes (7 nov)

**Problema.** Calcular o território em Python demora ~57 ms no 128×128. É quase todo o tempo da
procura.

**Ideia.** O repositório já tinha a mesma função compilada com Numba (`nb_territory`, em
`tron/optimized/features.py`): dá exatamente os mesmos números em **0,2 ms** (~300× mais rápido).

**O que mudou no código** (nos três agentes):

- a procura passou de `standard.py` para `search.py` (uma regra do repositório não deixa o
  `standard.py` usar Numba); o código da procura não mudou;
- o território passa a ser calculado só com `nb_territory` (não há versão Python de reserva);
- `play.py` compila o Numba ao importar, para a primeira jogada não ser lenta.

**Resultados.**

|                       | Python            | Numba    |
| --------------------- | ----------------- | -------- |
| minimax no 128×128   | 0,52 s por jogada | 0,002 s  |
| iterativo no 128×128 | 1 ronda           | 5 rondas |
| iterativo no 32×32   | 3 rondas          | 8 rondas |

Minimax contra o `greedy_space` no 128×128 (40 jogos, agora possível): rank médio 1,32 contra
1,68 — 14 vitórias, 26 empates, 0 derrotas.

**Fonte.** O próprio repositório: `README.md` ("Duas versões de tudo") e `tron/optimized/features.py`.

---

## 6. Perder o mais tarde possível — `agents/mm_delay_loss/` (7 nov)

**Problema.** Hoje todas as derrotas valem o mesmo (`−1 000 000`), quer o agente morra já no turno
seguinte, quer daqui a 5 rondas. Quando a procura conclui que todas as jogadas perdem, são todas
"iguais", e fica a primeira (`forward`), que pode ser a que morre mais cedo. Como a procura é
pessimista (o oponente sabe a minha jogada), essa "derrota certa" muitas vezes nem é real. Por isso
o importante é **aguentar o máximo possível**, para dar ao oponente tempo de errar.

**Ideia.** A nota de uma derrota passa a depender de quando acontece:

- derrota: `−1 000 000 − rondas que ainda faltava ver` (morrer mais tarde é menos mau);
- vitória: `+1 000 000 + rondas que ainda faltava ver` (ganhar mais cedo é melhor);
- território e empates não mudam.

Exemplo, numa procura de 5 rondas: a jogada A morre na ronda 1 (faltavam 4) e a B na ronda 4
(faltava 1). Antes valiam ambas −1 000 000 e ficava a primeira; agora A vale −1 000 004 e B
−1 000 001, e escolhe-se **B**.

**O que muda no código.** É uma cópia do `agents/mm_iterative`; só muda o `evaluate`, que passa a
receber `depth` (as rondas que faltam) e o soma às vitórias e subtrai às derrotas.

**Verificação.** `tests/test_delay_loss.py`: numa posição feita à mão, em frente e à esquerda batem
logo e à direita há um beco de 2 células. O `mm_iterative` joga **em frente** (morre já); o
`mm_delay_loss` vira **à direita** (aguenta mais 2 jogadas). Confronto entre os dois: ver a tabela
no fim da secção 7.

**Fontes.** AIMA, Figura 5.3 e §5.3 (págs. 305 e 315 do PDF): a nota de um estado terminal é a sua
utilidade, e a função de avaliação é nossa. A ideia de contar a distância até ao fim do jogo é o
que os programas de xadrez chamam *mate scores*; a Chess Programming Wiki tem essa página, mas não
está na pasta (só aparece referida em `Transposition_Table.html`, nas ligações "» Mate Scores").

---

## 7. Paranoico (vários oponentes) — `agents/mm_paranoid/` (7 nov)

**Problema.** Até aqui jogamos só contra o oponente mais próximo; os outros ficam parados como
paredes. No torneio há vários jogadores (o teste de contrato usa 14), e um segundo oponente pode
fechar-nos sem o agente o ver.

**Ideia.** Assumir que **todos os oponentes estão contra mim**, como se fossem uma só equipa. O
jogo de N jogadores passa a ser um jogo de 2: eu (MAX) contra a "coligação" (MIN). Tudo o que já
temos (minimax, alfa-beta, aprofundamento iterativo, perder tarde) funciona igual.

**O que muda no Tron.**

- Numa ronda, eu escolho a minha jogada e depois a coligação escolhe **as jogadas de todos os
  oponentes ao mesmo tempo**, já a saber a minha. Com k oponentes, são 3^k combinações.
- **Nota:** o meu território − o território de **todos** os oponentes juntos.
- Fim: eu morto → derrota; todos os oponentes mortos → vitória; um oponente morto passa a parede.
- **Só os k oponentes mais próximos** entram na procura (por exemplo k = 2); os restantes ficam
  parados como agora. Com k = 1 é exatamente o agente atual.

**O custo.** Cada oponente a mais multiplica as posições por 3: com 2 oponentes, 1 ronda são
3 × 9 = 27 posições; com 3, são 81. O alfa-beta continua a funcionar, mas poda menos do que com 2
jogadores. Por isso o k tem de ser pequeno.

**O que mudou no código** (cópia do `mm_delay_loss`):

- `nearest_opponents` devolve os `OPPONENTS = 2` oponentes mais próximos;
- `min_value` percorre todas as combinações de jogadas dos membros vivos da equipa
  (`itertools.product`);
- `evaluate`: o meu território − a soma dos da equipa; vitória só quando a equipa toda morreu.

**Verificação.** `tests/test_paranoid.py`: com 1 oponente joga igual ao `mm_delay_loss`; numa posição
feita à mão em que o 2.º oponente pode entrar na mesma célula que eu, com 1 oponente o agente vai em
frente (choque frente a frente) e com 2 vira à direita.

**Profundidade** no 128×128: 2–3 rondas (contra 5 com 1 oponente). Resultados: ver a tabela logo a seguir.

**Defeito conhecido.** É pessimista de mais: na realidade os oponentes também lutam entre si. A
tese de Sturtevant mostra que, mesmo assim, costuma compensar porque permite procurar mais fundo.

**Fontes.**

- Sturtevant 2003, tese (`artigos/`): §4.2 "Paranoid Algorithm", pág. 30 (pág. 41 do PDF) — a
  ideia e a nota "o meu valor − soma dos outros"; §4.2.1 "Paranoid Deficiencies", pág. 31 — o
  defeito; §5.1.1, págs. 43–45 (54–56 do PDF) — o alfa-beta poda menos com mais jogadores.
- Alternativa: *Best-Reply Search* (Schadd & Winands, `artigos/BestReplySearch.pdf`), em que só o
  oponente com a resposta mais forte joga em cada ronda. Ver a secção 11.

### Os sete primeiros lado a lado (7–8 nov)

**Porquê.** Antes de passar a ideias mais caras, confirmar que cada passo de 1 a 7 ganha ao anterior nos jogos, e não só nos testes de posições feitas à mão.

Todos com Numba, tabuleiro 32×32, 20 jogos por confronto, prazo real de 0,75 s por jogada. Para
correr comandos como estes: `python -m tron.evaluate <agente A> <agente B> --games 20 --size 32`.

#### 1 contra 1

Cada célula: vitórias / empates / derrotas **do agente da linha** contra o da coluna.

|                         | greedy_space | minimax         | mm_alphabeta    | mm_iterative    | mm_delay_loss   |
| ----------------------- | ------------ | --------------- | --------------- | --------------- | --------------- |
| **minimax**       | 10 / 10 / 0  | —              |                 |                 |                 |
| **mm_alphabeta**  | 10 / 10 / 0  | 0 / 20 / 0      | —              |                 |                 |
| **mm_iterative**  | 20 / 0 / 0   | 17 / 1 / 2      | 14 / 3 / 3      | —              |                 |
| **mm_delay_loss** | 20 / 0 / 0   | 19 / 1 / 0      | 19 / 1 / 0      | 2 / 17 / 1      | —              |
| **mm_paranoid**   | 20 / 0 / 0   | = mm_delay_loss | = mm_delay_loss | = mm_delay_loss | = mm_delay_loss |

- O `mm_alphabeta` empata sempre com o `minimax`: escolhem as mesmas jogadas.
- O `mm_delay_loss` não perde contra nenhum dos anteriores, e contra o `mm_iterative` quase tudo
  empata (17 em 20).
- Com um só adversário, o `mm_paranoid` faz exatamente o mesmo que o `mm_delay_loss` (a equipa tem
  um membro), por isso estes confrontos não foram repetidos.

#### Os 6 juntos — 32×32

Rank médio (1 = 1.º lugar, 6 = último; menor é melhor), com intervalo de confiança de 95%:

| agente                | rank médio    | IC 95%       |
| --------------------- | -------------- | ------------ |
| **mm_paranoid** | **2,30** | [1,65, 3,05] |
| minimax               | 3,35           | [2,58, 4,08] |
| mm_iterative          | 3,35           | [2,73, 3,95] |
| mm_delay_loss         | 3,77           | [3,10, 4,47] |
| mm_alphabeta          | 3,80           | [3,15, 4,45] |
| greedy_space          | 4,42           | [3,73, 5,10] |

- O `mm_paranoid` é claramente o melhor com vários jogadores: o intervalo dele não toca no do
  `mm_delay_loss`, que é o mesmo agente mas a ver só o oponente mais próximo.
- Entre os outros quatro agentes minimax os intervalos sobrepõem-se: com 20 jogos não dá para os
  ordenar.

#### Os 6 juntos — condições de torneio (128×128)

20 jogos, 1 s por jogada. O `mm_iterative` saiu, porque o `mm_delay_loss` é o mesmo agente com uma
melhoria. Entrou o `safe_random`, um baseline do repositório que joga ao acaso mas evita bater.

| agente                | rank médio    | IC 95%       | vitórias |
| --------------------- | -------------- | ------------ | --------- |
| **mm_paranoid** | **2,17** | [1,77, 2,60] | 45%       |
| mm_delay_loss         | 2,52           | [2,02, 3,05] | 30%       |
| mm_alphabeta          | 2,73           | [2,27, 3,23] | 15%       |
| minimax               | 3,33           | [2,83, 3,80] | 5%        |
| greedy_space          | 4,25           | [3,60, 4,80] | 10%       |
| safe_random           | 6,00           | [6,00, 6,00] | 0%        |

- A ordem é a esperada: cada passo fica à frente do anterior, e o `mm_paranoid` fica em 1.º.
- No 128×128 os intervalos do `mm_paranoid` e do `mm_delay_loss` sobrepõem-se. A vantagem do
  paranoico é menor do que no 32×32, porque no tabuleiro grande os oponentes estão longe e quase nunca
  há dois perto ao mesmo tempo. Além disso, com 2 oponentes só chega a 2–3 rondas de profundidade,
  em vez de 5.
- Todos os agentes minimax ficam claramente à frente do `greedy_space`. Nenhum teve incidentes:
  nenhuma jogada passou do tempo limite (máximo 0,87 s).

---

## 8. Território com todas as cabeças — `agents/mm_paranoid_all/` (9 nov)

**Problema.** No `mm_paranoid` os riders fora da equipa contam só como rasto: uma zona a que um deles chega
primeiro conta como minha, e a procura entra em espaço que vai perder.

**Ideia.** Esses riders continuam parados e fora da procura, mas as suas cabeças também disputam as células no
território: uma célula a que chegam primeiro não é de ninguém que eu conte. A nota continua a ser o meu território
− o da equipa.

**Verificação.** `tests/test_paranoid_all.py`: sem riders fora da equipa joga como o `mm_paranoid`; com um
terceiro adversário junto da zona livre, a nota desce.

**Fontes.** As do `mm_paranoid`; o território com todas as cabeças é o que a folha do `mcts` já usa.

---

## 9. Enchimento de fim de jogo — `agents/mm_fill/` (10 nov)

**Porquê (problema).** No ranking, o `mm_paranoid` fica muito mais perto do MCTS nos jogos parados quando todos ficam
isolados ("open") do que nos jogos completos: perde muito depois de ficar isolado. Isolado, o jogo passa a ser o
caminho mais longo dentro da minha região, e o território só conta células: a procura entra num beco ou parte a
região sem o ver, e gasta 0,75 s por jogada.

**Ideia.** Quando nenhum adversário vivo toca a minha região, deixar de procurar e jogar o enchimento do
repositório (`tron/optimized/fill.py`, o mesmo do `mcts`): a jogada que guarda mais células utilizáveis duas
jogadas à frente.

**Verificação.** `tests/test_mm_fill.py`: numa região fechada com um corredor de becos (16 células, 10
utilizáveis) e uma sala 2×6, vira para a sala em menos de 50 ms; o `mm_paranoid_all` com 3 rondas vai para o
corredor.

**Resultados.** 32 jogos, 17 riders, 128², 1 s (`mm_fill` + `mm_paranoid_all` + 15 `greedy_space`): lugar médio
2,80 contra 3,45; emparelhado, +0,66 lugares a favor do `mm_fill`, IC 95% [−0,66; 1,94]. A favor, ainda dentro do
ruído. Isolado, joga em ~1 ms.

**Fontes.** a1k0n, post-mortem (enchimento quando os jogadores ficam separados);
`experiments/2026-11-04-rooms-and-solver` no repositório.

---

## 10. Ordenação pela profundidade anterior — `agents/mm_ordering/` (10 nov)

**Problema.** O alfa-beta corta mais quando a melhor jogada de cada nó vem primeiro. As regras baratas da secção 3
não ajudaram; as fontes mandam ordenar pelo resultado da procura anterior, o que o aprofundamento iterativo já dá.

**Ideia.** Em cada nó guardar a jogada que a profundidade anterior achou melhor (a de valor mais alto nos meus
nós, a de valor mais baixo para mim nos da equipa, ou a que provocou o corte) e tentá-la primeiro na profundidade
seguinte. As outras ficam na ordem fixa. O valor da procura não muda, só o trabalho.

**Porque não uma tabela de transposição (Zobrist).** No Tron o rasto guarda o caminho, por isso dois caminhos
diferentes quase nunca dão a mesma posição: a tabela quase não teria acertos. Um nó identifica-se pelas jogadas
desde a raiz, e a tabela guarda só a melhor jogada, não valores.

**Resultados.** Posições avaliadas (21 posições, 17 riders, 128²): −55% com 2 rondas, −65% com 3. Profundidade em
0,75 s (34 posições): 3,3 → 3,9 rondas em média, nunca menos.
Nos jogos (32, 17 riders, 128², 1 s, `mm_ordering` + `mm_fill` + 15 `greedy_space`): lugar médio 3,47
contra 3,11; emparelhado, 0,36 lugares atrás, IC 95% [−1,17; 1,95]. A ronda a mais ainda não se vê nos
jogos.

**Contra os MCTS** (`experiments/2026-11-10-mm-vs-mcts-sizes`): 180 jogos de 6 riders (`mm_fill`, `mm_ordering` e os
MCTS com `net0`, `net1`, `net2` e sem rede), 60 em cada tamanho (32², 48², 64²), 1 s por jogada. Lugar médio (1 =
ganhou, 6 = último):

|                 | 32²           | 48²           | 64²           | todos (IC 95%)              |
| --------------- | -------------- | -------------- | -------------- | --------------------------- |
| `mm_fill`     | 3,79           | 3,57           | 3,80           | 3,72 [3,47; 3,96]           |
| `mm_ordering` | 3,48           | 3,88           | **2,84** | 3,40 [3,15; 3,66]           |
| MCTS `net0`   | 3,51           | **2,96** | 3,43           | 3,30 [3,07; 3,52]           |
| MCTS `net1`   | **3,17** | 3,41           | 2,99           | **3,19** [2,94; 3,44] |
| MCTS `net2`   | 3,29           | 3,52           | 3,65           | 3,49 [3,24; 3,73]           |
| MCTS sem rede   | 3,77           | 3,67           | 4,28           | 3,91 [3,66; 4,15]           |

- O `mm_ordering` não se distingue dos três MCTS com rede e fica à frente do MCTS sem rede (+0,51 lugares,
  IC [+0,10; +0,88]). O `mm_fill` fica atrás do `net0` e do `net1`.
- `mm_ordering` contra `mm_fill`: +0,32 lugares, IC [−0,08; +0,70]. Em 64², o tamanho mais perto do torneio, a
  diferença é clara: +0,96 [+0,30; +1,62]. Em 48² foi −0,32. Com três tamanhos e várias comparações, ainda não se
  pode dizer que a ordenação é melhor.
- Em 64² quase todo o jogo é enchimento: o minimax fica isolado cedo e joga em ~0,3 ms. Nunca passou de 769 ms.

**Fontes.** AIMA §5.2.4; Chess Programming Wiki, `Move_Ordering.html`, `Transposition_Table.html` ("Hash Move"),
`Iterative_Deepening.html`.

---

## 11. Best-Reply Search (BRS+) — `agents/mm_brs/` (da Beatriz, 11–12 nov)

**Problema.** O paranoico faz a equipa escolher as jogadas de todos os membros ao mesmo tempo: com k adversários são
3^k respostas por ronda. Por isso só entram os 2 mais próximos (9 respostas), e os outros ficam parados. Além disso,
assume que todos os adversários jogam contra mim ao mesmo tempo, o que é pessimista de mais (secção 7).

**Ideia (BRS, Schadd & Winands).** No nó dos adversários, **só um adversário joga**: aquele que tiver a resposta mais
forte contra mim. Não se escolhe à partida qual é: a procura experimenta as 3 jogadas de **cada** adversário e fica
com a pior para mim. Com k adversários são 3·k respostas em vez de 3^k, e dá para incluir todos.

```
                eu (MAX)
                   |  a minha jogada
          adversários (MIN)            ← 3·k ramos
     /    |    \     /    |    \
   A:f  A:e  A:d   B:f  B:e  B:d       ← só A responde (B joga a jogada por defeito), ou só B
```

**O que muda no Tron: BRS+ (Esser et al.).** No BRS original, os adversários que não respondem passam a vez. No Tron
não se pode passar: todos andam ao mesmo tempo. Se ficassem parados, seria como antes ("paredes"). Por isso usa-se a
variante BRS+: os outros adversários jogam uma **jogada por defeito**, escolhida por uma regra fixa. Aqui é a
`first_safe_move` (em frente, senão esquerda, senão direita, a primeira que não bate num rasto).

**O que mudou no código** (por cima do `mm_ordering`):

- `nearest_opponents` com todos os adversários vivos, do mais próximo para o mais longe;
- `min_value`: para cada adversário vivo e cada uma das suas 3 jogadas, um ramo em que esse adversário joga essa
  jogada e os outros a `first_safe_move`. O ramo identifica-se por `adversário × 3 + jogada`;
- a ordenação (`best_moves`) e o enchimento de fim de jogo ficam iguais aos do `mm_ordering`. Como os adversários
  vêm ordenados por distância, na primeira profundidade os mais próximos são vistos primeiro.

**Verificação.** `tests/test_mm_brs.py`: num nó MIN com 2 adversários há 6 ramos, cada um com o adversário certo a
jogar e o outro na jogada por defeito; a procura recebe todos os adversários vivos, por ordem de distância; isolado,
enche a sala certa em menos de 50 ms.

**Quanto ganha no Tron.** Menos do que nos artigos. Lá o ganho principal é haver mais nós MAX no caminho: num jogo à
vez com n jogadores, n camadas passam a 2. No Tron todos jogam ao mesmo tempo e o paranoico já tem 2 camadas por
ronda; sobra só a redução de 3^k para 3·k. Comparado com o `mm_ordering` (2 adversários, 9 respostas), com 5
adversários o BRS tem 15 respostas e não vai mais fundo. Profundidade completa em 0,75 s (7 posições, 20²/8²):

| riders vivos | `mm_brs` | `mm_ordering` |
| ------------ | ---------- | --------------- |
| 5            | 3, 4, 3    | 4, 4, 4         |
| 3            | 5, 5       | 4, 5            |
| 2            | 12, 14     | 12, 14          |

A vantagem real é outra: **todos os adversários entram na procura**, a custo linear.

**Defeitos conhecidos.**

- As jogadas por defeito escolhem-se sem olhar umas para as outras: dois adversários (ou um e o que está a
  responder) podem ir para a mesma célula e morrer os dois. São mortes falsas que deixam a nota otimista.
- Esser et al. avisam que o BRS+ depende muito da qualidade da jogada por defeito, e que a ordenação "paranoica"
  (jogadas que atacam o jogador da raiz) foi a melhor. A `first_safe_move` não ataca ninguém.

**Resultados.** No torneio com todas as versões (secção 16, 200 jogos a 0,25 s) ficou em 1.º em média (3,84), mas
sem se distinguir das outras. A 1 s contra o MCTS submetido (secção 22) é, com o `mm_maxn`, o melhor minimax. O `mm_brs_table`
(secção 13) e o `mm_brs_fast` (secção 19) partem daqui.

**Fontes.**

- Schadd & Winands 2011 (`artigos/BestReplySearch.pdf`): §III-A "Idea" — só o adversário com a resposta mais forte
  joga, mas todos são experimentados; §III-B, Algoritmo 1 — o pseudocódigo; §III-D — vantagens e defeitos
  (posições ilegais; jogadas dos adversários boas para mim ficam de fora).
- Esser, Gras, Winands, Schadd & Lanctot (`artigos/Esser-...-Improving-Best-Reply-Search.pdf`): §4.1 — BRS+, os
  outros adversários jogam uma jogada da ordenação em vez de passar; fim da §4.2 — o resultado depende da qualidade
  dessa jogada; §5 — a ordenação paranoica é melhor do que a max^n.
- Nijssen & Winands (`artigos/Nijssen-Winands_Overview-Multi-Player-Search.pdf`): comparação entre max^n, paranoico
  e BRS.

---

## 12. Os outros riders também andam (tabela dos adversários) — `agents/mm_table/` (17 nov)

**Problema.** Até ao `mm_ordering`, só os 2 adversários mais próximos (a "equipa") se mexem dentro da procura. Os
outros ficam parados: as cabeças contam no território, mas nunca avançam. No jogo real avançam, e podem entrar na
zona que a procura conta como minha.

**Ideia.** Em cada ronda simulada, cada rider fora da equipa joga **a sua jogada mais provável**, segundo uma tabela
P(seguir em frente) que o MCTS da equipa já usava. A tabela foi ajustada aos riders das outras equipas nos jogos da
equipa docente de 9–12 nov., e depende de três coisas: a jogada anterior do rider (em frente ou virou), quantas
jogadas livres tem (2 ou 3) e quantas células livres há à frente antes de uma parede. Quase sempre dá "em frente";
logo a seguir a virar e com uma parede perto, dá uma viragem. Cada um destes riders joga **uma** jogada só, não
ramifica, por isso a procura custa quase o mesmo.

**Porquê esta tabela.** No MCTS deu +1,13 lugares [+0,61; +1,64] (`experiments/2026-11-12-opponent-model`). A
pergunta era se o minimax ganhava o mesmo.

**Relógio adaptável** (`clock.py`). Em vez de 0,75 s fixos: 1 s − 50 ms de folga − 2× o maior atraso já medido. O
atraso é quanto a procura passa do prazo, porque o relógio só se verifica a cada avaliação. É a regra do MCTS.
Porquê: os 0,75 s fixos deixavam 0,25 s por usar em todas as jogadas; assim gasta ~0,95 s sem passar de 1 s.

**Resultados.**

- Profundidade (30 posições 128², 8 riders): 3,47 rondas no `mm_ordering` (0,75 s) → 3,57 no `mm_table` (0,95 s).
  O tempo a mais quase só paga o custo de mover os outros riders.
- Jogos (`experiments/2026-11-17-mm-opponent-table`: 127 jogos, 128², 8 riders, minimax a 0,25 s): `mm_table`
  contra `mm_ordering` +0,19 [−0,39; +0,80]. **Não melhora.**
- Hipótese (não medida): no minimax esses riders só pesam nas folhas, ao fim de 3–4 rondas, e quase nunca chegam a
  mudar o território. A secção 17 confirma-o por outro lado: só 6–12% dos nossos riders são fechados por um rider
  de fora.

**Fontes.** `experiments/2026-11-12-opponent-model`; Sturtevant 2003 (paranoico), como na secção 7.

---

## 13. BRS com a tabela — `agents/mm_brs_table/` (17 nov)

**Problema.** No `mm_brs` (secção 11) há dois desperdícios:

- os adversários que não respondem jogam a `first_safe_move` (em frente, senão esquerda, senão direita), uma regra
  que não sabe o que o rider costuma fazer;
- cada adversário experimenta sempre as 3 jogadas, mesmo longe e em estrada aberta, onde quase nunca vira. Com
  todos os adversários na procura, isto deixa o `mm_brs` em 2 rondas.

**Ideia.** Usar a tabela da secção 12 nas duas coisas:

1. a jogada por defeito passa a ser **a mais provável pela tabela**. É exatamente o BRS+ de Esser et al.: os
   adversários que não respondem jogam a jogada que uma ordenação põe primeiro;
2. **cortar as respostas improváveis**: cada adversário só experimenta as jogadas com pelo menos 5% (`CUT = 0,05`).
   Em estrada aberta, depois de seguir em frente, cada viragem vale 1–4%, por isso quase todos os riders longe de
   paredes ramificam 1 vez em vez de 3.

**Resultados.**

- Profundidade: 2,00 → **3,60** rondas (mín. 3, máx. 5). O ganho vem sobretudo do corte: à mesma profundidade
  avalia menos de metade das posições.
- Jogos (mesma experiência da secção 12): fica **atrás** do `mm_brs`, −0,57 [−1,11; −0,03]. Foi o único resultado
  claro dessa experiência.
- Porquê (hipótese, não medida): o corte deixa de ver as viragens raras, e uma viragem rara de um adversário perto
  é precisamente o que nos fecha. Era o risco que estava escrito antes de jogar. A lição: ver mais fundo não serve
  se se deixa de ver a jogada perigosa. O teste seria o BRS+ pela tabela sem o corte (`CUT = 0`), ainda por fazer.

**Fontes.** Schadd & Winands 2011 (BRS); Esser et al., §4.1 (BRS+) e fim da §4.2 (o resultado depende da qualidade
da jogada por defeito); `experiments/2026-11-12-opponent-model`.

---

## 14. Max-n: cada um joga para si — `agents/mm_maxn/` (17 nov)

**Problema.** O paranoico é defensivo de mais. A equipa escolhe a jogada pior para mim **mesmo que a mate**: bater
num rasto ou chocar de frente comigo, se isso me prejudicar. Perto da cabeça de um adversário, a procura vê sempre o
choque de frente e foge, por isso nunca se aproxima o suficiente para fechar ninguém. O Sturtevant descreve isto: o
paranoico assume que um jogador aceita uma perda enorme em troca de uma penalização pequena para nós.

**Ideia (max-n).** Cada rider tem a sua própria nota e cada um maximiza a sua:

- nota de cada rider: o seu território; morto, −WIN (pior quanto mais cedo); único vivo da procura, +WIN;
- em cada ronda escolhemos nós, depois cada membro vivo da equipa, cada um a saber as jogadas escolhidas antes dele;
  depois movem-se todos ao mesmo tempo;
- empates: decide-se contra nós.

Exemplo: o adversário pode (a) chocar comigo e morrermos os dois, ou (b) virar e ficar com 300 células. O paranoico
assume (a), porque é o pior para mim; o max-n assume (b), porque é o melhor para ele.

**O custo: sem alfa-beta.** O alfa-beta precisa de um só número, que um lado sobe e o outro desce. No max-n há um
número por jogador, e só se pode podar quando somam sempre o mesmo. Os territórios não somam uma constante (os riders
fora da equipa também ficam com células), por isso a procura vê todos os nós e chega menos fundo. É a troca de que
fala o Sturtevant: um modelo dos adversários mais realista contra menos profundidade.

O resto é o `mm_table` (equipa de 2, os outros pela tabela, enchimento, relógio adaptável). A ordenação
(`best_moves`) sai: sem cortes, não poupa nada.

**Resultados.**

- 200 jogos com todas as versões a 0,25 s (secção 16): não se distingue das outras (contra o `mm_paranoid_all`
  −0,08 [−0,47; +0,31]). A 0,25 s é prejudicado, porque sem alfa-beta perde mais profundidade do que perderia a 1 s.
- A 1 s, contra o MCTS submetido (secção 22): é dos dois melhores minimax.

**Fontes.** N. Sturtevant, *AI for Traditional Games* (Univ. Denver, 2013), Lecture 8 (max-n, empates, poda) e
Lecture 9 (análise do paranoico, empates contra a raiz). O max-n é de Luckhardt & Irani 1986.

---

## 15. Estratégia ofensiva — `agents/mm_offensive/` (17 nov)

**Ideia.** O oposto do paranoico: em vez de me proteger, ataco. Escolho um adversário alvo (o **líder** da equipa, o
que tem mais território) e, nos meus níveis da árvore, escolho a jogada **pior para ele**, não a melhor para mim. Os
adversários jogam em max-n, como na secção 14.

**Porquê experimentar.** Zuckerman, Felner & Kraus dizem que o paranoico só é razoável se houver razões para crer que
os outros nos querem atacar, e apresentam o ofensivo como o complemento. No Tron fechar um adversário é uma forma
natural de ganhar. O artigo já avisava: sozinho, o ofensivo foi o pior no Hearts (16% dos torneios, contra ~23% do
max-n), porque ao atacar o líder enfraquece-se. Mas também mostra que atacar compensa mais em jogos onde é fácil
prejudicar os outros (o Risk mais do que o Hearts), e o Tron podia ser um desses.

**Diferenças em relação ao artigo.** Ataca sempre (sem limiares); o líder escolhe-se só entre os 2 adversários da
procura; empates entre jogadas igualmente más para o alvo vão para a melhor para nós.

**Resultado.** O pior de longe: lugar 7,87 em 8, nunca ganhou, morre por volta do turno 186 (secção 16). A causa só se
percebeu na secção 17 e corrigiu-se na 18.

**Fonte.** Zuckerman, Felner & Kraus, "Mixing Search Strategies for Multi-Player Games", IJCAI 2009: §2 e Figura 1 (a
estratégia ofensiva), §4.1, Experiência 3 (o ofensivo sozinho), §5 (o "opponent impact").

---

## 16. Todas as versões no mesmo torneio (18 nov)

**Porquê.** Cada versão tinha sido medida em condições diferentes (17 riders, contra os MCTS, contra
`greedy_space`...). Para o relatório é preciso pô-las lado a lado, nas mesmas partidas.

**Partidas** (`experiments/2026-11-17-mm-all-versions`): 200 jogos, 128², 8 riders, uma versão em cada lugar, todas a
**0,25 s** por jogada (para caber em poucas horas e para que só o algoritmo mude).

| agente              | lugar médio (IC 95%) | vitórias | turnos sobrevividos |
| ------------------- | --------------------- | --------- | ------------------- |
| `mm_brs`          | 3,84 [3,58; 4,09]     | 14,0%     | 1554                |
| `mm_table`        | 3,88 [3,62; 4,15]     | 17,5%     | 1542                |
| `mm_paranoid_all` | 4,00 [3,76; 4,25]     | 11,5%     | 1497                |
| `mm_ordering`     | 4,08 [3,80; 4,34]     | 16,5%     | 1460                |
| `mm_maxn`         | 4,08 [3,83; 4,33]     | 11,0%     | 1474                |
| `mm_brs_table`    | 4,10 [3,83; 4,38]     | 15,5%     | 1452                |
| `mm_fill`         | 4,14 [3,85; 4,41]     | 12,5%     | 1464                |
| `mm_offensive`    | 7,87 [7,77; 7,96]     | 0,0%      | 186                 |

- **Os sete primeiros não se distinguem**: todos os intervalos se sobrepõem. A 0,25 s, nenhuma mudança desde o
  `mm_paranoid_all` se vê nos jogos.
- O `mm_offensive` fica atrás de todos em 191 a 199 dos 200 jogos.
- Nenhuma jogada passou de 1 s, 0 incidentes.

**O que se tirou daqui.** Se as mudanças não se veem, ou o problema está noutro sítio, ou 0,25 s esconde as
diferenças. Antes de mudar mais alguma coisa às cegas, era preciso saber **como é que os minimax perdem**.

---

## 17. Como acabam os minimax (23 nov)

**Porquê.** Para escolher a próxima mudança com base no sítio onde realmente se perde, e não num palpite.

**Como** (`experiments/2026-11-23-mm-deaths`): as 327 partidas das secções 12 e 16 repetidas a partir das jogadas
guardadas (2 616 riders). Cada rider classifica-se pela forma como acabou:

- **fechado por nós**: foi a nossa própria jogada que tapou a última passagem da nossa região;
- **fechado pela equipa / por um rider de fora**: foi o rasto desse rider que a tapou;
- **choque de cabeças** (dois riders a entrar na mesma célula) ou **choque** num rasto.

**Resultados.**

- **96–100% dos minimax acabam fechados numa região.** Choques de cabeças: 18 em 2 035 riders; choques num rasto: 3.
- **O enchimento não é o problema**: o solver enche 99,6–99,7% do máximo possível da região (2–3 células perdidas).
- **Em 60–68% dos casos fechamo-nos com a nossa própria jogada**, por volta do turno 340, numa região de ~1 100
  células (mediana). Em 90–96% desses casos havia outra jogada que ficava numa região aberta, de 3 500–5 700 células
  (mediana, com os outros parados). Em 76% fechámo-nos **do lado mais pequeno**. O MCTS fecha-se a si próprio só em
  33% dos casos, e mais tarde (turno 516).
- **É o tamanho da região no fecho que decide o lugar:**

| região no fecho | lugar médio |
| ---------------- | ------------ |
| < 250 células   | 7,1          |
| 500–1 000       | 5,6          |
| 1 500–2 000     | 2,6          |
| ≥ 2 000         | 1,8          |

- Fechados por um rider de fora: só 6–12%, e com os melhores lugares (quem nos fecha de longe costuma deixar-nos uma
  região grande). Isto explica porque mover esses riders pela tabela (secção 12) não mudou nada.
- O `mm_offensive` é o caso à parte: **88% dos seus riders morreram a bater num rasto**.

**O que quer dizer.** Os minimax perdem **na escolha da região quando o tabuleiro se parte**, por volta do turno
300–400: aceitam ficar do lado mais pequeno. Isso aponta para a avaliação (o território conta como nossas células
disputadas que depois não ficam connosco, e não vê que uma jogada nos fecha) e para a profundidade. Não aponta para
os choques de cabeças nem para o enchimento.

**Limites.** "Havia uma jogada aberta" é um teste de uma jogada com os outros parados, não uma prova de que havia
fuga. E os minimax jogaram a 0,25 s.

**Fonte.** O teste de "fechado por nós" é o do `experiments/2026-11-08-mistake-finder` (`selfseal_scan.py`).

---

## 18. Correção do ofensivo: a nossa morte vem primeiro (24 nov)

**Problema.** Repetindo 25 das mortes do `mm_offensive` a partir das jogadas guardadas, a versão antiga escolhia a
jogada fatal **nas 25**, sempre com 2 rondas de profundidade e nunca com 1.

**Porquê.** Num ramo em que morremos, a procura acaba logo e o território do alvo lê-se ao fim de 1 ronda. Nos ramos
em que vivemos, lê-se ao fim de 2, quando o alvo já cresceu mais um pouco. Comparavam-se notas tiradas em momentos
diferentes, e a morte parecia "o melhor ataque" por 10–40 células. A nossa vida simplesmente não entrava na escolha.

**Correção.** Nos nossos níveis, uma jogada ordena-se por:

1. vivos antes de mortos;
2. entre mortes, a mais tardia (como na secção 6);
3. a pior para o alvo;
4. a melhor para nós.

Além disso, na raiz nunca se joga contra um rasto se houver uma célula livre ao lado. Nas mesmas 25 posições, a
versão corrigida não escolhe a jogada fatal em nenhuma. O artigo não trata disto porque no Hearts e no Risk ninguém
morre a meio do jogo.

**Resultado em jogos.** Sobrevive mais (423 turnos em vez de 186), mas continua último (secção 22).

---

## 19. Procura mais rápida (24 nov)

**Porquê.** A secção 17 aponta para a profundidade, e as mudanças ao modelo dos adversários não se viam nos jogos.
Mais velocidade = mais rondas no mesmo tempo.

**O que mudou.**

- **`result()` com Numba.** O passo de jogo dentro da procura (`mm_paranoid_all`, `mm_table` e todos os que deles
  herdam) passou do `step` em Python para o `nb_step` compilado.
- **Fazer e desfazer** (`step_undoable` / `undo_step` em `tron/standard/rules.py`, e os gémeos `nb_` em
  `tron/optimized/rules.py`). Em vez de copiar o tabuleiro em cada nó, joga-se no mesmo tabuleiro e repõe-se depois
  de procurar o filho. Guarda-se só o que muda: cabeças, direções, vivos e as células que passaram a rasto. É a
  técnica dos motores de xadrez. Testado contra o `step` e a repor tudo exatamente, vários turnos em profundidade.
- **`agents/mm_brs_fast/`**: a procura do `mm_brs` toda compilada numa só função recursiva em Numba, com fazer e
  desfazer. As melhores jogadas lembradas passam de um dicionário indexado pelo caminho para uma árvore de índices.
  O relógio lê-se de dentro do código compilado (`objmode`) e, como o Numba não apanha exceções, o fim do tempo liga
  uma bandeira que desfaz a recursão.

**Verificação.** A cada profundidade fixa, o `mm_brs_fast` dá a mesma jogada, o mesmo valor e as mesmas melhores
jogadas lembradas que o `mm_brs` (posições de 12², 16² e 128²).

**Resultado.** 1,18× mais rápido a profundidade fixa; em 0,75 s chega às mesmas rondas (2,73 contra 2,80, dentro do
ruído). **Porque tão pouco:** ~85% do tempo é o território das folhas; copiar tabuleiros e o Python à volta eram só
~15%. Para ir mais fundo é o próprio território que tem de ficar mais barato.

**Fontes.** Chess Programming Wiki, "Copy-Make" e "Unmake Move" (páginas não guardadas na pasta); documentação do
Numba (recursão, `objmode`).

---

## 20. MP-Mix: escolher a procura antes de cada jogada — `agents/mm_mpmix/` (24 nov)

**Problema.** Paranoico, max-n e ofensivo são bons em situações diferentes: defender-se quando se vai à frente,
travar quem vai à frente, ou jogar normalmente. Até aqui cada agente usava sempre o mesmo.

**Ideia (MP-Mix).** Antes de cada jogada, medir quem vai à frente (o território de cada um, só entre nós e os 2
adversários mais próximos, que são os que as nossas procuras conseguem atingir) e escolher:

- **nós lideramos por ≥ `TD`** → **paranoico** (o `mm_brs_fast`): defender a vantagem;
- **um adversário lidera por ≥ `TO`** → **ofensivo** contra ele (o `mm_offensive` corrigido): travar o líder;
- **nos outros casos** → **max-n** (o `mm_maxn`).

`TD = TO = 200` células para começar (~10% do espaço de um rider num jogo de 8). O artigo diz que os limiares
dependem do jogo e têm de ser afinados.

**Porquê.** No artigo, o MP-Mix ganhou mais torneios do que o max-n e o paranoico. E era a forma, com fonte, de usar
o ofensivo só quando faz sentido, em vez de sempre (que foi o que falhou na secção 15).

**Verificação** (`tests/test_mm_mpmix.py`): cada caso escolhe o modo certo; com `TD = TO = ∞` joga como o `mm_maxn`.

**Resultado.** Pior do que o `mm_maxn` e o `mm_brs` sozinhos, e claramente atrás do MCTS (secção 22).

**Fonte.** Zuckerman, Felner & Kraus 2009, §3 e Algoritmo 1; §4.1 (resultados no Hearts); §5 (o "opponent impact").

---

## 21. Jogadas simultâneas a sério — `agents/mm_brs_sm/` (24 nov)

**Problema.** Desde a secção 1, todos os minimax deixam os adversários responder **já a saber** a nossa jogada. No
Tron toda a gente joga ao mesmo tempo. Perto de um adversário, isto faz o paranoico achar que todas as células
disputadas estão perdidas (o adversário "sabe" para onde vamos) e afastar-se.

**Ideia.** Nas primeiras `NASH_ROUNDS` rondas, em vez de "jogo eu, depois eles", monta-se uma **matriz**: as linhas
são as nossas 3 jogadas, as colunas as respostas do BRS (um adversário experimenta uma das suas 3 jogadas, os outros
jogam a primeira segura). Cada célula é o valor da posição depois de todos jogarem. Duas formas de ler a matriz:

- **`"nash"`**: o valor do jogo como no par-ou-ímpar: a melhor mistura das nossas jogadas contra a pior coluna,
  escolhida **sem ver** a nossa. Fica entre o paranoico (nós primeiro) e o otimista (eles primeiro). Na raiz joga-se a
  jogada com mais peso na mistura;
- **`"table"`**: as jogadas de cada adversário pesadas pela tabela da secção 12; fica-se com a melhor linha.

Abaixo dessas rondas, continua o paranoico do `mm_brs` com alfa-beta.

**Custo.** A matriz não se poda tão bem como o alfa-beta (o corte do artigo poupa muito menos). Em 0,75 s,
2,12 → 2,00 rondas: custa ~0,1 ronda.

**Verificação** (`tests/test_mm_brs_sm.py`): o resolvedor dá 0 no par-ou-ímpar; em 150 matrizes ao acaso a mistura
garante o valor dado; com a matriz só na raiz, o valor de Nash nunca fica abaixo do valor paranoico.

**Resultados.** Ainda por medir (arena contra o `mm_brs` e o `mm_brs_fast`).

**Fonte.** Saffidine, Finnsson & Buro, "Alpha-Beta Pruning for Games with Simultaneous Moves", AAAI 2012 (o mesmo
artigo que na secção 1 dizia que o Tron é simultâneo).

---

## 22. Contra o MCTS submetido, a 1 s (24–27 nov)

**Porquê.** Desde 10 nov. (secção 10) nenhum minimax tinha jogado contra o agente do torneio tal como é submetido,
nem a 1 s por jogada. As secções 12–16 foram todas a 0,25 s.

**Primeira tentativa: 5 riders** (`experiments/2026-11-23-mm-vs-mcts-1s`). O MCTS submetido + `mm_table`, `mm_brs`,
`mm_paranoid_all` e `mm_maxn`, 128², 1 s. Interrompida com 10 jogos (o computador reiniciou) e abandonada: com só 5
riders os jogos chegavam aos 2000 turnos com vários vivos, e um em cada três confrontos acabava empatado.

| agente              | lugar médio (1 a 5) | IC 95%       |
| ------------------- | -------------------- | ------------ |
| `mm_maxn`         | 2,50                 | [1,90; 3,25] |
| MCTS submetido      | 2,50                 | [1,80; 3,35] |
| `mm_brs`          | 2,85                 | [2,25; 3,50] |
| `mm_paranoid_all` | 3,50                 | [2,95; 4,10] |
| `mm_table`        | 3,65                 | [2,85; 4,45] |

Nenhum intervalo emparelhado exclui claramente o 0 (`mm_maxn` contra `mm_paranoid_all` +1,00 [0,00; +1,80];
`mm_brs` contra `mm_table` +0,80 [0,00; +1,55]).

**Segunda: 16 riders, como no torneio** (`experiments/2026-11-25-mm-vs-mcts-16`). 12 cópias do MCTS submetido +
`mm_mpmix`, `mm_maxn`, `mm_brs` e `mm_offensive` (corrigido), 128², 1 s, 10 jogos (25–27 nov.), código fixo do commit
`8b7f689`.

| agente                      | lugar médio (1 a 16) | IC 95%         | turnos sobrevividos |
| --------------------------- | --------------------- | -------------- | ------------------- |
| MCTS submetido (12 lugares) | 7,61                  | [6,85; 8,36]   | 884                 |
| `mm_brs`                  | 8,70                  | [6,40; 10,90]  | 836                 |
| `mm_maxn`                 | 9,40                  | [6,65; 12,15]  | 695                 |
| `mm_mpmix`                | 11,90                 | [9,70; 14,10]  | 587                 |
| `mm_offensive`            | 14,65                 | [13,30; 15,65] | 423                 |

Emparelhado contra a média dos 12 MCTS no mesmo jogo (< 0: o minimax atrás):

| agente           | diferença | IC 95%           | à frente / atrás |
| ---------------- | ---------- | ---------------- | ------------------ |
| `mm_brs`       | −1,09     | [−3,41; +1,41]  | 3 / 7              |
| `mm_maxn`      | −1,79     | [−4,71; +1,14]  | 4 / 6              |
| `mm_mpmix`     | −4,29     | [−6,40; −2,00] | 2 / 8              |
| `mm_offensive` | −7,04     | [−8,12; −5,62] | 0 / 10             |

- **`mm_brs` e `mm_maxn`** ficam atrás do MCTS em média, mas com 10 jogos não se distinguem dele. Os 10 jogos foram
  todos ganhos por um MCTS.
- **O MP-Mix fica claramente atrás do MCTS** e, em média, atrás do `mm_maxn` (−2,50) e do `mm_brs` (−3,20), embora
  esses dois intervalos ainda toquem no 0. Misturar as três procuras não ajudou: cada vez que escolhe o ofensivo,
  herda o pior agente.
- **O `mm_offensive` corrigido continua último**: atrás do `mm_brs` nos 10 jogos (−5,95 [−7,60; −4,25]). Atacar
  sempre não serve no Tron, tal como no Hearts.
- Os minimax não tiveram incidentes (máximo 968 ms); o MCTS teve 1 jogada fora de tempo.
- **Ressalva sobre o `mm_mpmix`** (descoberta a 3 dez., ver o início de "De 2 a 7 de dezembro"): no modo paranoico ele usa o `mm_brs_fast`, que nesse commit tinha a tabela das melhores jogadas feita para 8 riders (21 ramos por nó dos adversários). Com 16 riders há até 45, e os ramos a mais escreviam nas entradas de outros nós. O valor de cada ramo não muda, só a ordem em que são tentados; não sabemos quanto custou. Os outros três minimax desta tabela não usam o `mm_brs_fast`.

**Conclusão até agora.** Os dois melhores minimax a 1 s são o `mm_brs` (paranoico com BRS sobre todos os
adversários) e o `mm_maxn`. Nenhum bate o MCTS submetido.

---

# Ponto da situação a 1 de dezembro

Esta parte fica como estava escrita a 1 dez., porque explica as escolhas das secções 23–28. O que lhe
aconteceu está em "O que ficou da lista de 1 de dezembro (8 dez)", mais abaixo.

O limite real é **4 de dezembro**, a última corrida semanal; a 10 de dezembro entregam-se o código, o relatório e o
vídeo. Regras como antes: o que não mostrar ganho no prazo fica no relatório como ideia falhada; só vai para o `main`
antes de uma corrida o que ganhar com intervalo de confiança.

## O que aconteceu à lista de 10 de novembro

A lista de 10 nov. (Texel, rede de valor, TDLeaf/TreeStrap, rede de política, ProbCut, minimax à AlphaZero) **não foi
feita**. O tempo foi para o modelo dos adversários (12–13), max-n, ofensivo e MP-Mix (14, 15, 18, 20), o diagnóstico
das mortes (17), a velocidade (19) e as jogadas simultâneas (21). Do lado das redes só houve o teste preliminar da
rede de política (abaixo). As ideias ficam registadas, com as fontes, para o relatório:

- **Afinar os pesos da avaliação (Texel).** Nota = soma pesada de várias medidas; os pesos por regressão logística
  sobre os jogos de `data/games`. Fonte: Chess Programming Wiki, `Texels_Tuning_Method.html`.
- **Rede de valor nas folhas.** Trocar ou completar o território por uma rede pequena treinada com `data/games`. A
  `net1` do MCTS custa ~24 µs por rider contra ~150 µs do território, por isso cabe. Fontes: Chess Programming Wiki,
  `NNUE.html`; Lai 2015, Giraffe.
- **Treinar essa rede com a própria procura (TDLeaf(λ) / TreeStrap).** Só depois da anterior. Fontes: Baxter,
  Tridgell & Weaver 1999; Veness, Silver, Uther & Blair 2009.
- **Rede que ordena as jogadas.** Teste preliminar (não ficou no repositório): ordenar pela cabeça de política da
  `net1` deu o mesmo valor mas não poupou trabalho (−10% de posições a 1–2 rondas, +4% a 3). Hipótese: a rede prevê
  a jogada que cada adversário faria **para si**, e o paranoico precisa da que mais **me** prejudica. Fontes: Chess
  Programming Wiki, `Move_Ordering.html`; Lai 2015.
- **ProbCut.** Uma procura rasa prevê a funda; corta-se quando a rasa fica muito fora de [α, β]. Fontes: Buro 1995 e
  1997.
- **Minimax treinado à AlphaZero.** Fora de questão antes de 4 dez. Fonte: Cohen-Solal & Cazenave 2023.

## O que os resultados de agora pedem

1. **Usar o tempo todo.** Desde os resultados de 24 nov. o limite é **1,5 s** por jogada (`MOVE_LIMIT_S` no
   `tron/engine.py` do `main`), mas os minimax continuam a 0,75 s (`mm_brs`, `mm_brs_fast`) ou a 1 s
   (`agents/mm_table/clock.py`, `LIMIT_S = 1.0`, usado pelo `mm_maxn`). Sobram ~0,5 s por jogada, e a secção 17 diz
   que a profundidade importa. É a mudança mais barata.
2. **Não se fechar do lado pequeno** (secção 17). A avaliação de território não vê que uma jogada nos fecha numa
   região mais pequena. O post-mortem do a1k0n tem a ideia com fonte: os pontos de articulação (células que, se
   ocupadas, partem a região em duas) e as "chamber trees" (o grafo das salas ligadas por essas células), e o exemplo
   em que o território de Voronoi engana porque só conta o espaço que toca no adversário. Falta lê-lo com cuidado e
   decidir antes de escrever código.
3. **Medir o `mm_brs_sm`** (secção 21) contra o `mm_brs` e o `mm_brs_fast`, com `"nash"` e `"table"`.
4. **`mm_brs_table` sem o corte** (`CUT = 0`, secção 13): separa o efeito da jogada por defeito do efeito do corte.
5. **Mais jogos de 16 riders** (secção 22): com 10 jogos os intervalos do `mm_brs` e do `mm_maxn` contra o MCTS
   têm ±2,5 lugares.

## Tabela de ablações para o relatório — até 6 dez

Cada passo, do `minimax` ao último agente, com o lugar médio e o intervalo de confiança nas mesmas condições
(paranoico contra BRS contra max-n, com e sem tabela). As secções 16 (a 0,25 s) e 22 (a 1 s, contra o MCTS) já dão a
maior parte; falta juntar os agentes das secções 1–7 nas mesmas condições. Fecha a 6 de dezembro, para sobrarem 4
dias para o relatório.

---

# De 2 a 7 de dezembro

O que se fez a partir da lista de 1 dez. Todas as variantes partem do `mm_brs_fast` e são medidas contra ele.

## Antes de mais: o `mm_brs_fast` com 16 riders (3 e 5 dez)

**Porquê.** O torneio tem até 16 riders, e as experiências de dezembro iam pôr o `mm_brs_fast` em mesas de 16 contra
o MCTS. A tabela das melhores jogadas lembradas (secção 19) tinha sido feita para 8 riders: 21 ramos por nó dos
adversários (3 × 7). Com 16 riders há até 45, e o código compilado em Numba não verifica limites, por isso os ramos a
mais escreviam nas entradas de outros nós (e, no fim da tabela, fora dela).

**O que mudou.** `MAX_RIDERS = 17` (3 dez., commit `0221223`), e uma proteção em `_child_of` (5 dez., `61df66e`):
um ramo para lá da largura da tabela continua a ser procurado, mas não é lembrado. Testes para 16 riders e para mais
do que a tabela aguenta (`tests/test_mm_brs_fast.py`).

**Consequência.** O valor de cada ramo nunca mudou, só a ordem em que se tentavam. Afeta o `mm_mpmix` da secção 22
(ver a ressalva aí); os agentes das secções 23–28 já têm a correção.


---

## 23. A árvore de câmaras nas folhas — `agents/mm_brs_chambers/` (2–3 dez)

**Porquê.** É o ponto 2 da lista de 1 dez.: 60–68% dos minimax fecham-se sozinhos, quase sempre do lado mais pequeno
(secção 17). O território soma todas as células a que chegamos primeiro, mesmo as de dois quartos de que só se pode
encher um, por isso não vê que uma jogada nos parte a região. O a1k0n tinha a resposta com fonte, e o primeiro esboço
da função e do agente foi da Beatriz.

**Ideia.** Partir o território de cada rider em **câmaras** nos pontos de corte (células que, tapadas, o dividem em
dois; de uma câmara para a seguinte não há regresso). Uma câmara está no **battlefront** quando toca numa célula de
outro rider. O valor de uma câmara é o maior de: ficar (as suas células, no máximo as que um caminho pisa num tabuleiro
de xadrez); seguir para uma filha fora do battlefront (as suas células + a filha); seguir para uma filha no
battlefront (só os passos até à entrada + a filha, porque se enchermos esta primeiro o adversário fica com a outra).
A folha é o nosso valor menos a soma dos adversários, como no `mm_brs_fast`; a procura não muda.

Exemplo: num quarto de 20 células, a um passo de uma sala partilhada onde nos cabem 100, o território dá 120 e as
câmaras dão 101.

**Diferença da fonte.** O a1k0n só usa "ficar" em câmaras sem filhas; assim uma sala de 1 000 células com uma ponta de
3 no battlefront valeria pouco mais do que a ponta. Aqui "ficar" conta sempre.

**Custo.** ~4× o território por folha (o esboço custava ~8×): 2,00 rondas em 0,75 s, contra 2,63.

**Resultados** (`experiments/2026-12-02-mm-chambers`, 128², 8 riders, 4 de cada; positivo = câmaras à frente):

| jogos | diferença | à frente / atrás |
| --- | --- | --- |
| 12, a 0,25 s | −0,42 [−1,35; +0,65] | 3 / 7 |
| 140, profundidade 1 | +0,28 [−0,00; +0,56] | 76 / 53 |
| 24, profundidade 2 | −0,22 [−0,89; +0,49] | 9 / 13 |

- À mesma profundidade avalia talvez um pouco melhor (profundidade 1), mas a tempo perde a ronda que o custo come.
- Não se fecha menos: 67% dos riders fechados por nós (território 62%), e mais cedo (turno 288 contra 326).
- **A descoberta que levou à secção 24** (`seals.py`): nos 54 fechos por nós em que havia uma jogada aberta, a
  avaliação preferia fechar em 49, e com razão: fechar dava ~900–1 300 células, ficar aberto só 75–100 de território
  nosso. **No momento do fecho já é tarde**: o espaço perdeu-se antes. Nos últimos 100 turnos antes do fecho, a parte
  das câmaras desce de 1,02 para 0,53 da parte justa.

**Fontes.** a1k0n, *Google AI Challenge post-mortem* (2010), secção "applied graph theory", e `max_articulated_space`
em `MyTronBot.cc`; a ideia da árvore de câmaras é do iouri, no fórum do concurso (citada pelo a1k0n). Componentes
biconexas pelo algoritmo de Tarjan, como em `tron/standard/fill.py`.

---

## 24. Manter a fronteira até à parte justa — `agents/mm_brs_fair/` (2–4 dez)

**Porquê.** A secção 23 mostrou que, quando nos fechamos, já não há nada melhor a fazer: o espaço perde-se nas jogadas
anteriores, quando nos deixamos afastar da fronteira com os outros. A regra tem de atuar em **todas** as folhas, não
só no momento do fecho.

**Ideia.** Um bónus na folha enquanto temos menos do que a parte justa do tabuleiro:

    território nosso − dos adversários + W × fronteira × max(0, 1 − território nosso / parte justa)

- **parte justa:** células livres ÷ riders vivos; **fronteira:** pares de células vizinhas, uma nossa e outra
  alcançada que não é nossa (0 quando estamos fechados);
- ao chegar à parte justa o bónus desaparece, e fechar deixa de custar. `W = 0` é o `mm_brs_fast`.

Não usa as câmaras, para medir só este efeito.

**Resultados** (`experiments/2026-12-02-mm-fair`, 128², 8 riders; positivo = `mm_brs_fair` à frente):

| W | jogos | diferença |
| --- | --- | --- |
| 1 | 60, prof. 1 | +0,08 [−0,31; +0,48] |
| 4 | 60, prof. 1 | +0,02 [−0,43; +0,47] |
| 16 | 60, prof. 1 | −0,70 [−1,14; −0,27] |
| **2** | 200, prof. 1 (sementes novas) | +0,10 [−0,11; +0,32] |
| 2 | 12, a 0,25 s | +0,35 [−0,35; +1,02] |

O bónus não atrasa os fechos (turno mediano 199 contra 196) e, com peso grande, só piora. Empata.

**Contra o agente submetido** (`experiments/2026-12-02-mm-fair-vs-mcts`). Porquê: era o ponto 5 da lista (mais jogos
de 16 riders, no tempo do torneio, que desde 24 nov. é 1,5 s).

- 8 `mm_brs_fair` (a 1,25 s) contra 8 MCTS submetidos (a 1,5 s), 4 jogos: −2,69 [−3,88; −1,31], atrás nos 4. Sem o
  `mm_brs_fast` na mesa não diz se o bónus ajuda, e parte correu à bateria.
- Por isso a Beatriz correu (4 dez.) 10 jogos com 8 MCTS, 4 `mm_brs_fair` e 4 `mm_brs_fast` (minimax a 0,75 s):

| | diferença | à frente / atrás |
| --- | --- | --- |
| `mm_brs_fast` contra o MCTS | −0,63 [−2,45; +0,98] | 6 / 4 |
| `mm_brs_fair` contra o MCTS | −0,99 [−2,36; +0,28] | 3 / 6 |
| `mm_brs_fair` contra o `mm_brs_fast` | −0,36 [−2,49; +1,80] | 5 / 5 |

  Nenhum intervalo exclui o 0: com o `mm_brs_fast` ao lado, o bónus não se vê, e os dois minimax ficam perto do MCTS.

**Fontes.** A regra é nossa, sem fonte. A fronteira é o "battlefront" do a1k0n (2010); a procura é a do `mm_brs_fast`.

---

## 25. Uma folha aprendida (DL e RL) — `agents/mm_brs_value/` (5–6 dez)

**Porquê.** Duas avaliações feitas à mão (secções 23 e 24) não ganharam ao território. Em vez de adivinhar outra,
aprendê-la dos jogos: era a ideia principal da lista de 10 nov. (rede de valor, Texel, TDLeaf/TreeStrap), que tinha
ficado por fazer. E o MCTS da equipa já tinha uma rede de valor (`value_basic`) barata o suficiente para as folhas.

**Ideia.** A procura do `mm_brs_fast` sem mudanças, com a folha trocada pela `learned_value` de `agents/mcts/value.py`:
território calibrado + a correção de uma MLP (12 → 256 → 128 → 1) sobre os 12 números do passe de território, que
prevê o **lugar final** entre os riders vivos. Os dados: 1 700 jogos de 8 `mm_brs_fast` à profundidade 1 (346 126
posições), para caber num dia.

**O que se tentou, por esta ordem, e porquê cada passo** (`experiments/2026-12-05-mm-learned-leaf`; todas contra o
`mm_brs_fast` à profundidade 1, 200 jogos, negativo = a folha aprendida atrás):

| versão | porquê | diferença |
| --- | --- | --- |
| `value_basic` (a rede do MCTS) | já existia | −0,55 [−0,79; −0,30] |
| `v1_scratch` (treinada nos jogos do minimax) | a do MCTS prevê pior do que o próprio território nos jogos do minimax | −0,92 [−1,13; −0,72] |
| RootStrap (2 voltas) | a `v1` prevê o lugar 18% melhor mas joga pior; aprender o valor da própria procura | −0,46 e −0,52 |
| comparação (RankNet) | a `v1` quase não distingue as 3 jogadas de uma posição; treiná-la a ordenar irmãs | −0,25 [−0,47; −0,02] |
| ciclo de RL (Expert Iteration, 2 voltas) | a procura com a própria rede como professor | −0,14 [−0,36; +0,09] e −0,56 |
| janela 15×15 à volta da cabeça | os 12 números não dizem o que acontece 2 rondas à frente | −0,92 [−1,13; −0,71] |
| DAgger (2 voltas) | a rede de janela erra nas posições a que ela própria chega | −0,52 e −0,50 |

**Resultado.** Nenhuma ganha ao território; só a 1.ª volta do ciclo de RL não se distingue dele.

**Porquê não ganha** (medido, não palpite):

- a rede nova prevê bem o lugar **em média**, mas entre as 3 jogadas de uma posição a diferença é 0,004 de lugar
  (mediana; o território vê 28 células), e a procura passa a escolher pelo ruído;
- um professor a 3 rondas quase nunca muda a escolha do de 2 (3,8% das posições);
- jogando cada jogada até ao fim nas posições onde o território hesita, o resultado é **caos**: mudar uma jogada de um
  rider a ~104 casas muda o nosso lugar quase tanto como mudar a nossa (36,7% contra 41,2%);
- onde o território parece errar por um gargalo, afinal acerta (fugir do gargalo acaba pior; ressalva: as
  continuações foram à profundidade 1).

**Fontes.** Chess Programming Wiki, `Texels_Tuning_Method.html` e `NNUE.html` (uma avaliação pequena ajustada a
resultados, dentro do alfa-beta); Lai 2015, *Giraffe* (arranque supervisionado); Veness, Silver, Uther & Blair 2009
(RootStrap/TreeStrap); Tesauro 1989 (treino por comparação); Burges et al. 2005 (a perda RankNet); David, Netanyahu &
Wolf 2016 (*DeepChess*); Anthony, Tian & Barber 2017 (Expert Iteration, com o minimax como perito); Ross, Gordon &
Bagnell 2011 (DAgger; não está na pasta); Ross & Bagnell 2014 (AggreVaTe) e Tesauro & Galperin 1996 (cada jogada
jogada até ao fim).

---

## 26. Uma rede para os adversários — `agents/mm_brs_opp/` (5–6 dez)

**Porquê.** A folha não tinha mais a dar (secção 25), mas a rede podia entrar noutro sítio. No BRS+, enquanto um
adversário experimenta as suas 3 jogadas, os outros jogam uma jogada fixa, a primeira segura, e Esser et al. avisam
que o BRS+ depende muito da qualidade dessa jogada (secção 11). A tabela da secção 12 acertava só em 6% das viragens,
e o `mm_brs_table` perdeu sobretudo pelo corte das respostas raras (secção 13). Por isso: um modelo melhor, **sem
cortar nada**.

**Ideia.** Os adversários que não ramificam jogam a **jogada que uma rede prevê** (BRS+). A rede (MLP 677-128-64-3)
lê a janela 15×15 do rider, as jogadas livres e as células livres em frente. Nos jogos de teste:

| | acerta na jogada | acerta nas viragens |
| --- | --- | --- |
| primeira jogada segura (`mm_brs_fast`) | 90,3% | 3% |
| tabela dos hábitos (`mm_brs_table`) | 90,3% | 6% |
| **rede (`opp1`)** | **93,8%** | **45%** |

**Resultados.**

- Profundidade 1, 400 jogos: +0,07 [−0,11; +0,24]. Com a folha aprendida (`rl1`) ao mesmo tempo: −0,50.
- **A tempo** (0,75 s, 100 jogos), a porta que decide: −0,08 [−0,42; +0,26]. Empata.
- **Porque se treinou outra rede.** A `opp1` aprendeu com jogos à profundidade 1, e o minimax a tempo vira muito mais
  (24% das jogadas com escolha, contra 10%): aí a `opp1` acerta menos do que a primeira jogada segura (74,9% contra
  75,7%). A `opp_mix`, treinada também em jogos a tempo e nos 44 jogos semanais das outras equipas, prevê 81% a tempo e
  76% nas outras equipas. À profundidade 1 dá +0,16 [−0,06; +0,38]; a tempo, −0,10 [−0,43; +0,24] (contra a `opp1`
  nas mesmas sementes, −0,02). **Prever muito melhor não muda os lugares.**

Hipótese (não medida): com 2–3 rondas, a jogada fixa dos que não ramificam pesa pouco ao lado do adversário que
ramifica.

**Fontes.** Esser, Gras, Winands, Schadd & Lanctot (BRS+, §4.1–4.2); Schadd & Winands 2011 (BRS); Knegt, Drugan &
Wiering 2018 (modelar os adversários no Tron, com uma janela à volta da cabeça).

---

## 27. Jogadas simultâneas, medidas (6 dez) — `agents/mm_brs_sm/`

**Porquê.** O `mm_brs_sm` (secção 21) nunca tinha sido medido: era o ponto 3 da lista de 1 dez. Com a rede da secção
26 havia também uma terceira forma de ler a matriz.

**Resultados** (profundidade 1 contra o `mm_brs_fast`, 200 jogos, as mesmas sementes da secção 26):

| modo | como lê a matriz | diferença |
| --- | --- | --- |
| `nash` | valor do jogo de soma zero (Saffidine et al.) | **0,00 [−0,23; +0,24]** |
| `table` | respostas pesadas pela tabela dos hábitos | −0,18 [−0,40; +0,04] |
| `net` | respostas pesadas pela rede da secção 26 | **−0,31 [−0,55; −0,07]** |

- O `nash` empata exatamente: tratar as jogadas como simultâneas não ganha nada.
- **Um modelo melhor perde mais.** Explicação mais provável: com a média, uma resposta perigosa mas rara (o
  adversário vira para a célula onde vamos entrar) pesa só ~5%, em vez de decidir a linha como no paranoico. Quanto
  mais confiante o modelo, menos nos protege. Por isso a ideia de cortar as respostas improváveis com a rede (como o
  `mm_brs_table` fazia com a tabela) ficou por fazer: tudo indica que perderia.

**Fontes.** Saffidine, Finnsson & Buro 2012; Esser et al. (BRS+); `experiments/2026-11-12-opponent-model` (a tabela).

---

## 28. A procura repartida pelos núcleos — `agents/mm_brs_par/` (6–7 dez)

**Porquê.** O ponto 1 da lista de 1 dez. (usar mais tempo e ir mais fundo), e a secção 17 dizia que a profundidade
importa. A secção 19 mostrou que num só núcleo já não há muito a ganhar (85% do tempo é o território das folhas). Mas
a máquina do torneio tem 8 núcleos, e o minimax só usava um.

**Ideia (YBWC, "Young Brothers Wait").** O alfa-beta é sequencial: cada ramo corta mais por conhecer os irmãos. O YBWC
procura primeiro, sozinho, o "irmão mais velho" (o melhor da profundidade anterior, que a ordenação da secção 10 põe
à frente) e só depois reparte os outros pelos núcleos, com o valor dele como limite. Faz-se no nó dos adversários
debaixo de cada jogada nossa da raiz, que no BRS é largo (21 ramos com 8 riders, 45 com 16). Cada ramo paralelo
procura numa cópia do tabuleiro; o relógio é um `threading.Timer` que liga a bandeira de tempo esgotado, porque o
código compilado em vários núcleos não pode ler o relógio do Python.

**Resultados** (`experiments/2026-12-06-mm-parallel`).

- A profundidade fixa, a mesma jogada e valor que o `mm_brs_fast` em 146 procuras; 2,6–2,8× mais rápido com 4 núcleos.
- Em 0,75 s: 2,87 rondas contra 2,30 (8 núcleos; mediana 2 → 3), mas nunca chega à 4.ª, nem a 1,25 s. Os núcleos de
  eficiência deste Mac quase não contam.
- **Nos jogos perde** para o `mm_brs_fast`, com 4 lugares de cada:

| tempo por jogada | jogos | diferença | à frente / atrás |
| --- | --- | --- | --- |
| 0,75 s | 4 | −2,25 | 0 / 4 |
| 1,25 s | 5 | −1,0 [−2,6; +0,6] | 2 / 3 |

São poucos jogos, mas todos para o mesmo lado. Como a procura a profundidade fixa é a mesma, a perda vem da ronda a
mais e não de um erro do paralelo. Hipótese por testar: na 3.ª ronda os adversários respondem com a melhor jogada sobre
todos os ramos, a avaliação fica mais paranoica e o agente mais passivo.

**Fontes.** Feldmann, Monien, Mysliwietz & Vornberger 1989, *Distributed Game-Tree Search* (YBWC); Marsland & Campbell
1982, *Parallel Search of Strongly Ordered Game Trees*; Brockington 1996, *A Taxonomy of Parallel Game-Tree Search
Algorithms*. **Nenhuma está na pasta das fontes; são referências de memória, por confirmar antes do relatório.**

---

# O que ficou da lista de 1 de dezembro (8 dez)

| ponto da lista de 1 dez. | o que se fez | resultado |
| --- | --- | --- |
| 1. usar o tempo todo | `mm_brs_fair` a 1,25 s (24); `mm_brs_par` a 1,25 s e em 8 núcleos (28) | ir uma ronda mais fundo não ajudou; os minimax continuam a 0,75 s por omissão |
| 2. não se fechar do lado pequeno | câmaras (23), parte justa (24), gargalos (25) | nenhuma ganha ao território; no fecho já é tarde |
| 3. medir o `mm_brs_sm` | secção 27 | `nash` empata, `table` e `net` perdem |
| 4. `mm_brs_table` sem o corte | não se fez assim; o `mm_brs_opp` (26) é a mesma ideia com um modelo muito melhor | empata |
| 5. mais jogos de 16 riders | 4 + 10 jogos contra o MCTS (24) | o `mm_brs_fast` fica perto do MCTS (−0,63 [−2,45; +0,98]) |
| tabela de ablações (até 6 dez) | não está no repositório | por fazer |

**Da lista de 10 nov.:** a rede de valor, o Texel (uma avaliação ajustada a resultados) e o TreeStrap (na forma
RootStrap) foram feitos na secção 25 e não ganharam; a rede que ordena as jogadas ficou no teste preliminar; o
ProbCut e o minimax à AlphaZero não se fizeram.

**Conclusão a 8 dez.** O melhor minimax continua a ser o BRS+ sobre todos os adversários: o `mm_brs` e o mesmo
algoritmo mais rápido, o `mm_brs_fast`. Todas as variantes de dezembro foram medidas contra ele e nenhuma o bate:
umas empatam (câmaras, parte justa, rede dos adversários, `nash`), outras perdem (folha aprendida, `table`/`net`,
vários núcleos). Contra o MCTS submetido, nenhum minimax se distingue dele com os jogos que houve, mas todos ficam
atrás em média. A lição geral: no Tron com 8–16 riders, a partir de 2–3 rondas, o resultado de cada jogada fica
dominado pelo caos dos outros riders (secção 25), por isso nem avaliar melhor nem ver mais fundo se nota nos lugares.

**O que falta até 10 dez. (entrega do código, relatório e vídeo).**

1. A tabela de ablações para o relatório: cada passo nas mesmas condições (as secções 16 e 22 dão a maior parte).
2. Confirmar as referências do YBWC (secção 28), que não estão na pasta.
3. Ideias registadas, sem tempo para as medir: os gargalos com continuações à profundidade 2 (secção 25); o
   `mm_brs_par` na máquina do torneio, com 8 núcleos iguais.

---

# Fontes

Por ordem de primeira utilização. Os ficheiros estão em `~/Desktop/Referencias Agentes Tron/`.

| fonte | secções | ficheiro |
| --- | --- | --- |
| Russell & Norvig, *Artificial Intelligence: A Modern Approach*, 4.ª ed., Pearson 2020: §3.4.4, §5.2–5.3 | 1–4, 6, 10 | `livros/dokumen.pub_artificial-intelligence-a-modern-approach-...pdf` |
| a1k0n, *Google AI Challenge post-mortem*, 2010 | 1, 2, 4, 9, 1 dez, 23, 24 | `tron-especifico/a1k0n_Google-AI-Challenge-post-mortem.html` |
| Saffidine, Finnsson & Buro, "Alpha-Beta Pruning for Games with Simultaneous Moves", AAAI 2012 | 1, 21, 27 | `artigos/Saffidine-Finnsson-Buro_2012_AlphaBeta-Simultaneous-Moves.pdf` |
| Chess Programming Wiki: Move Ordering, Iterative Deepening, Time Management, Transposition Table | 3, 4, 6, 10 | `chess-programming-wiki/*.html` |
| Chess Programming Wiki: Copy-Make, Unmake Move; documentação do Numba | 19 | não guardadas |
| Sturtevant, *Multi-Player Games: Algorithms and Approaches*, tese, UCLA 2003 | 7, 12, 14 | `artigos/Sturtevant_2003_Tese-Multi-Player-Games.pdf` |
| Sturtevant, *AI for Traditional Games*, Univ. Denver 2013, Lectures 8–9 | 14 | não guardado |
| Luckhardt & Irani, "An Algorithmic Solution of N-Person Games", AAAI 1986 (max-n) | 14 | `artigos/Luckhardt-Irani_1986_MaxN.pdf` |
| Schadd & Winands, "Best-Reply Search for Multi-Player Games", IEEE TCIAIG 2011 | 7, 11, 13, 25–27 | `artigos/BestReplySearch.pdf` |
| Esser, Gras, Winands, Schadd & Lanctot, "Improving Best-Reply Search" (BRS+) | 11, 13, 26, 27 | `artigos/Esser-Gras-Winands-Schadd-Lanctot_Improving-Best-Reply-Search.pdf` |
| Nijssen & Winands, "An Overview of Search Techniques in Multi-Player Games" | 11 | `artigos/Nijssen-Winands_Overview-Multi-Player-Search.pdf` |
| Zuckerman, Felner & Kraus, "Mixing Search Strategies for Multi-Player Games", IJCAI 2009 | 15, 20 | `artigos/Zuckerman-Felner-Kraus_2009_MP-Mix.pdf` |
| Chess Programming Wiki: Texel's Tuning Method, NNUE | 1 dez, 25 | `chess-programming-wiki/*.html` |
| Lai, *Giraffe: Using Deep Reinforcement Learning to Play Chess*, 2015 | 1 dez, 25 | `artigos/Lai_2015_Giraffe.pdf` |
| Baxter, Tridgell & Weaver, TDLeaf(λ), 1999 | 1 dez | `artigos/Baxter-Tridgell-Weaver_1999_TDLeaf-lambda.pdf` |
| Veness, Silver, Uther & Blair, "Bootstrapping from Game Tree Search", NIPS 2009 | 1 dez, 25 | `artigos/Veness-Silver-Uther-Blair_2009_TreeStrap.pdf` |
| Buro, ProbCut (1995) e Multi-ProbCut (1997) | 1 dez | `artigos/Buro_1995_ProbCut.pdf`, `artigos/Buro_1997_...pdf` |
| Cohen-Solal & Cazenave, "Minimax Strikes Back", AAMAS 2023 | 1 dez | `artigos/Cohen-Solal-Cazenave_2023_Minimax-Strikes-Back.pdf` |
| Tesauro, "Connectionist Learning of Expert Preferences by Comparison Training", NIPS 1988 | 25 | `artigos/Tesauro_1989_Comparison-Training.pdf` |
| Burges et al., "Learning to Rank using Gradient Descent" (RankNet), ICML 2005 | 25 | `artigos/Burges-et-al_2005_RankNet.pdf` |
| David, Netanyahu & Wolf, *DeepChess*, ICANN 2016 | 25 | `artigos/David-Netanyahu-Wolf_2016_DeepChess.pdf` |
| Anthony, Tian & Barber, "Thinking Fast and Slow with Deep Learning and Tree Search", NIPS 2017 | 25 | `artigos/Anthony-Tian-Barber_2017_Expert-Iteration.pdf` |
| Ross, Gordon & Bagnell, "A Reduction of Imitation Learning ..." (DAgger), AISTATS 2011 | 25 | não guardado |
| Ross & Bagnell, AggreVaTe, 2014 | 25 | `artigos/Ross-Bagnell_2014_AggreVaTe.pdf` |
| Tesauro & Galperin, "On-line Policy Improvement using Monte-Carlo Search", NIPS 1996 | 25 | `artigos/Tesauro-Galperin_1996_Monte-Carlo-Policy-Improvement.pdf` |
| Knegt, Drugan & Wiering, "Opponent Modelling in the Game of Tron using RL", ICAART 2018 | 26 | `tron-especifico/Knegt-Drugan-Wiering_2018_Opponent-Modelling-Tron-RL.pdf` |
| Feldmann et al. 1989 (YBWC); Marsland & Campbell 1982; Brockington 1996 | 28 | não guardados, por confirmar |

Fontes do próprio repositório: `README.md` e `tron/optimized/` (secção 5), `experiments/2026-11-04-rooms-and-solver`
(9), `experiments/2026-11-12-opponent-model` (12, 13, 21, 27), `experiments/2026-11-08-mistake-finder` (17) e as
pastas de cada experiência citada em cada secção.
