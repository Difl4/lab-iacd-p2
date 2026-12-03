# Um campo realista: as outras equipas imitadas a partir das transcrições (1–3 Dez)

**Pergunta.** Até 1 de dezembro testávamos cada variante do nosso agente contra campos feitos dos nossos próprios
agentes (cópias do MCTS submetido, das variantes em teste e dos minimax da equipa). No torneio não há nenhuma cópia
nossa. Um resultado medido num campo assim vale para o torneio?

**Resposta: não, e construímos um campo que vale.** No mesmo dia, o agente submetido acabou em 6,96 ± 0,94 lugares
numa ronda e em 8,81 ± 1,23 na seguinte (≈ 2,3 erros-padrão), só porque os lugares à volta mudaram: numa partida os
lugares somam sempre o mesmo, e as variantes novas tiravam lugares ao agente de base (talvez por o contrariarem). Um
contraste medido assim depende do campo. O campo novo tem **um só lugar em teste e 15 lugares que imitam as 15 outras
equipas**, construídos a partir das transcrições oficiais (21 Nov–1 Dez), e foi calibrado até o agente submetido
ficar onde fica no torneio.

O relatório (`python report.py`), com uma partida inteira do campo e os gráficos: [`report.html`](report.html).

## Porque não bastava o torneio diário

Cada dia de torneio tem 8 partidas. A 1 de dezembro os nossos lugares foram 4, 12, 9, 3, 9, 14, 2 e 7 (desvio-padrão
4,3), por isso o intervalo de 95% da média de um dia é ±3,0 lugares: um dia não distingue duas versões. Precisávamos de centenas de partidas num campo parecido com o
do torneio.

## Como se construiu

1. **Quanto tempo gasta cada equipa** (`team_analysis/time_mode.py`, `results/time_mode.txt`): por equipa, o tempo
   mediano por jogada consoante a distância ao rider mais próximo, e quantas vezes a jogada coincide com a de um
   `voronoi_greedy` (vai para onde ganha mais células de Voronoi num passo). Três famílias:
   procura pesada (MotoGPt 549 ms, MCP 400–600, ihavenomouthbutimustscream 400–1 155, tron-labs 800–1 301, nós ~1 440),
   procura leve com momentos fundos (AAA, TronAI: 35 ms longe de todos, ~380 ms quando há alguém a menos de 16 células),
   e heurísticas rápidas (Tronyaty 10–13 ms, por-definir 5–7 ms, expired 7–8 ms, PIN 15 ms).
   **Tronyaty e Encurralados são o `voronoi_greedy`**: concordância 0,99–1,00 em todas as distâncias.
   **O tempo não decide a força**: o MotoGPt (0,55 s) é o primeiro, a aarv (~10 ms) fica perto de nós.
2. **Quando mudaram de agente** (`team_analysis/drift.py`, `results/drift.txt`): por equipa e por dia, a concordância
   com o `voronoi_greedy`, o tempo mediano e a fração de viragens. As mudanças veem-se: MotoGPt ~6 ms → 549 ms a partir
   de 24 Nov; Encurralados passa a `voronoi_greedy` a 17 Nov, Tronyaty a 19 Nov; MCP 7 → 751 ms (20–24) → 430–510 ms;
   overfit 1 000 ms (23–27) → ~50 ms (30 Nov–1 Dez); TronAI 33 → 440–485 ms (30 Nov–1 Dez). Os modelos das equipas
   treinam-se só nos dias depois da última mudança.
3. **Um lugar por equipa (campo v1)**: cada equipa recebeu o agente da nossa biblioteca que mais se parece com ela
   (minimax com a tabela dos adversários, `mm_maxn`, `mm_paranoid_all`, ...), a uma fração do relógio escolhida pela
   família de tempos. O MotoGPt, o primeiro, é o nosso MCTS com o orçamento inteiro.
4. **Calibração, ronda 1** (`results/calibration_round1.txt`, 8 partidas): o agente submetido (o lugar em teste, a
   ¼ do orçamento, como todas as partidas destes testes) ficou em **4,62 ± 2,24** — no torneio fica em 6,8–7,0 — e
   selou com 1,06 partes justas de território (no torneio 0,62). O campo era fraco demais: PIN, Tronyaty e por-definir
   muito abaixo do real, TronAI e AAA muito acima. Parada às 8 partidas.
5. **Clones** (`team_analysis/team_data.py`, `team_train.py`): uma rede pequena por equipa que joga a jogada
   diretamente, sem procura (o tronco da CNN de trilhos congelado + uma cabeça por equipa), treinada nas jogadas reais
   da equipa. O critério: ganhar ao "hábito constante" da equipa (a frequência com que segue em frente, vira à
   esquerda, à direita) em log-verosimilhança, com o intervalo calculado por partida. A primeira versão treinava em
   todos os dias e o clone do expired perdeu para o hábito: a equipa tinha mudado de agente. A versão guardada
   (`results/win_chain.log`) treina cada equipa só desde a sua última mudança e testa-a a 1 Dez: aarv +0,319
   [+0,296; +0,341] (nas viragens acerta 0,58 contra 0,01 do hábito), por-definir +0,310, Tronyaty +0,257 (acerta
   0,965 das jogadas), PIN só +0,054 [+0,035; +0,085]. A AAA não tem clone: mudou de agente a 1 Dez. Os clones das
   equipas fortes (`results/clones2.log`) não entram no campo; servem para prever adversários (ver o exploit).
6. **Fases** (`team_analysis/phase_agree.py`, `results/phase_*.txt`): por fase do jogo (abertura 0–50, 50–200, 200+,
   selado), qual dos imitadores acerta mais. Tronyaty é `voronoi_greedy` em todas (1,000 / 1,000 / 1,000 / 0,993);
   expired é `greedy_space` na abertura e `voronoi_greedy` depois de selado; PIN é `greedy_space`. Os lugares
   **híbridos** usam o melhor imitador de cada fase (`field_seats.py`, `HYBRID`); `test_clone_seat.py` confirma que o
   híbrido do Tronyaty repete ≥ 98% das jogadas reais numa partida de teste, e o da aarv ≥ 80%.
7. **Como enchem** (`fill_profiles.json`): eficiência de enchimento medida nas transcrições (turnos depois de selar /
   tamanho da região). 13 das 16 equipas enchem 0,98–1,00 (nós 0,985); overfit 0,83, expired 0,73, PIN 0,49. Cada
   lugar do campo morre depois da fração da sua região que a equipa costuma encher (sorteada por partida e lugar, igual
   nos dois braços de um par).
8. **Calibração, ronda 2** (`results/calibration_round2.txt`, 19 partidas, mesmas sementes): o agente submetido em
   **7,24 ± 2,37** (alvo 6,8–7,0), selagem 0,79 (alvo 0,62). Ficaram perto do real PIN (12,03 / 12,02), overfit,
   MCP, MotoGPt, carreta e TronGame. Ficaram longe tron-labs (5,4 / 8,2), AAA (7,2 / 9,7) e TronAI (7,3 / 9,8), fortes
   demais, e aarv e por-definir, fracos demais (11,4 / 7,1 e 12,0 / 8,2).
9. **Ajustes finais (campo v3, o usado nos testes; `field_seats.py`, `TEAMS`, `HYBRID`, `VG_MIX`)**: AAA e TronAI
   passam a `greedy_space` (fortes demais e ambas mudaram de agente); tron-labs fica com 0,3 s; Tronyaty e
   Encurralados jogam `voronoi_greedy` com uma probabilidade que depende da distância à cabeça mais próxima (0,98 /
   0,9 / 0,85 e 0,98 / 0,8 / 0,75), e o clone no resto, para ficarem tão previsíveis como as equipas reais (0,925 e
   0,80 de concordância); aarv e por-definir misturam `voronoi_greedy` (0,3 e 0,5) com o clone (o clone sozinho deixava
   a aarv em 11,4 contra 7,1). `test_field_seats.py` verifica que estes lugares concordam com o `voronoi_greedy` tanto
   como a equipa real (±0,12, ≥ 60 jogadas). Os 7 testes da pasta passam (3 Dez, na árvore com que o campo correu).
10. **Verificação do campo v3, feita só depois** (`final_places.py`, `results/calibration_final.txt`; 163 partidas,
   todas as do agente submetido neste campo, nos dois computadores): o agente submetido acaba em **5,79 ± 0,56**,
   contra 6,8–7,0 no torneio. **O campo final é mais fácil do que o torneio**, por ~1,0–1,2 lugares, e os erros vão
   nos dois sentidos: ihavenomouth (5,2 / 6,9), tron-labs (5,7 / 8,2) e TronGame (6,4 / 8,4) fortes demais; aarv
   (10,8 / 7,1), Encurralados (7,9 / 6,3), AAA (11,7 / 9,7) e TronAI (11,4 / 9,8) fracos demais. Os ajustes de 1 Dez à
   noite (passo 9) foram feitos para o exploit não ser favorecido por adversários previsíveis demais, e ninguém voltou
   a medir o lugar do agente depois deles.

## Como se mede uma variante

`session_field.py` joga uma partida de 16 lugares: a ordem dos lugares e os 15 adversários dependem só da semente, e
o lugar em teste é o mesmo nos dois braços. Uma variante joga as mesmas sementes que o agente de base; o resultado é a
diferença de lugar por semente, com o intervalo de 95% sobre os pares (`paired_summ.py`). Antes do primeiro jogo fixa-se
uma regra de futilidade: a partir de 50 pares, para-se se a probabilidade de o intervalo final excluir o zero, assumindo
que a verdade é um ganho de 0,2 lugares, ficar abaixo de 5%. O desvio-padrão de uma diferença emparelhada é ~4,9 lugares (medido nos pares do exploit e da MLP ensinada): ±1,4
lugares com 50 pares, ±1,0 com 100, e ~370 pares para ±0,5.

Os resultados das variantes medidas neste campo estão nas experiências seguintes:
[`2026-12-01-exploit`](../2026-12-01-exploit) (prever cada equipa e usá-lo na procura) e
[`2026-12-02-field-reverification`](../2026-12-02-field-reverification) (o peso do lugar, a MLP ensinada nos erros, a
folha `life`) e [`2026-12-02-cell-weights`](../2026-12-02-cell-weights) (a evolução dos pesos das células).

## Limites

- Os imitadores das equipas fortes são aproximações: nenhum agente nosso joga como o MotoGPt, o MCP ou a
  ihavenomouthbutimustscream (a melhor concordância numa biblioteca de 18 agentes, cada um com o relógio que a equipa
  usou nessa jogada, foi 0,77, 0,70 e menos: `results/match_*.txt`). O campo acerta na força, não no estilo.
- As equipas mudam de agente; o campo é o de 21 Nov–1 Dez.
- O campo final é mais fácil do que o torneio (passo 10): o agente em teste fica em 4.º de 16 em vez de ~7.º. As
  diferenças emparelhadas medidas nele comparam duas variantes contra os mesmos adversários, mas adversários mais
  fracos do que os reais: uma variante que só ajuda contra adversários fortes pode não aparecer.
- Na ronda 2, a selagem do lugar em teste ainda era mais tardia e maior do que no torneio (0,79 contra 0,62 partes
  justas).

## Ficheiros

| ficheiro | o que é |
|---|---|
| `field_seats.py` | os 15 lugares (equipas → imitador, relógio, híbridos por fase, clones, perfis de enchimento) e os lugares em teste |
| `session_field.py`, `run_field.sh` | uma partida emparelhada; o lançador de sessões em vários núcleos |
| `field_profile.py` | o lugar médio de cada lugar contra o lugar real da equipa, e o perfil do lugar em teste |
| `paired_summ.py` | a diferença emparelhada entre dois braços |
| `final_places.py` | o lugar de cada lugar no campo final, a partir das partidas guardadas |
| `fill_profiles.json` | as eficiências de enchimento medidas por equipa |
| `test_field_seats.py`, `test_clone_seat.py` | os testes: o emparelhamento, os relógios por lugar, os híbridos repetem as jogadas reais, as entradas dos clones são as do treino |
| `team_analysis/` | os scripts da análise das transcrições (tempos, mudanças, fases, clones, biblioteca) |
| `results/` | as saídas: calibrações, tempos, mudanças, fases, clones, biblioteca |
| `games/field_game.json` | a partida animada no relatório (semente 9997000, a primeira do agente submetido no campo v3) |
| `report.py` | escreve `report.html` |

## Correr

Os scripts correram com a árvore do agente da altura (`main` de 1 Dez + os perfis de enchimento em
`tron/evaluate.py`), apontada por `CODE`; os clones precisam dos pesos `team_<equipa>.npz` (não incluídos: ~1 MB cada).

```bash
CODE=<árvore do agente> PY=<python> OUT=jogos TEST=field_seats:deployed FIRST=9997000 LEN=1 SESSIONS=50 \
  CPUS="0 1 2 3" FRACTION=0.25 bash run_field.sh
python field_profile.py jogos                    # o campo está calibrado?
python paired_summ.py jogos_variante jogos_base  # uma variante contra a base, por semente
```
