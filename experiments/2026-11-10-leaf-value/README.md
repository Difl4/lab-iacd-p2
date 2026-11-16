# Valor aprendido nas folhas da procura

**Pergunta.** A procura avalia cada posição a que chega (cada folha) pelo território de agora: as células livres a
que cada rider chega primeiro, combinadas com o lugar por território. Este valor nunca aprende: de geração para
geração só muda a rede que escolhe que jogadas experimentar primeiro. A rede 1 foi muito melhor do que a procura
sem rede, as seguintes não se distinguiram dela (torneio interno, `experiments/ranking`). Um valor aprendido a partir
das partidas consegue avaliar melhor as folhas, e com isso jogar melhor?

**Resposta curta.** Prevê melhor (21% menos erro, em todas as fases do jogo), mas **não joga melhor**: nas partidas
emparelhadas a 1 s por jogada empata com o território, ou fica pior. A seguir: treinar a rede de jogadas em
partidas jogadas com o valor aprendido (em curso), porque a rede atual aprendeu a seguir uma procura avaliada pelo
território.

## 1. Os dados

- `dataset.py` refaz as 790 partidas 128² com 17 riders do arquivo (`data/games`): ciclo, braços da receita da
  geração 3, partidas emparelhadas, tabuleiros alternativos. A cada 10 turnos, para cada rider vivo: os factos
  abaixo, e o alvo: **o lugar final entre os riders vivos nesse momento** (1 = sobrevive a todos, 0 = o primeiro a
  cair), na escala dos valores da procura. 975 428 posições; 1 partida em 10 (pelo id) fica de fora do treino:
  88 partidas, 109 532 posições de teste.
- Cada rider dá um resultado por partida: ~13 600 resultados independentes, por isso só modelos pequenos.

## 2. Os factos (só medições do tabuleiro, sem juízos)

| grupo | o quê |
|---|---|
| básicos (12) | o território de agora e as suas partes, as nossas células, as do maior e do médio adversário, riders vivos, quão cheio está o tabuleiro, se estamos isolados e quantas células ainda enchemos, adversários a ≤ 7 células, distância ao mais próximo |
| bordas do território (5) | células nossas que tocam outras, células livres à volta, quantos adversários as têm |
| tampões (5) | **células únicas cujo enchimento corta a nossa região em duas** (pontos de articulação, procura em profundidade de Tarjan a partir da cabeça): com o pior tampão, quantas células ficamos e quantas perdemos, a que distância está, e quem lá chega primeiro (a margem) |
| tampões dos adversários (5) | os mesmos factos dos outros riders, e o nosso lugar por eles |
| passado recente (64) | quanto mudou cada um destes números nos últimos 10 e 30 turnos, nosso e dos adversários |

Uma primeira versão tinha também juízos ("ameaça" a ≤ 5 passos, "oportunidade falhada", "em perigo"): não
acrescentaram nada (`results/fit_with_threat_features.json`, erro 0,0476 contra 0,0477 só com factos), e verificar se
uma ameaça é real exigiria simular fugas. Ficaram de fora.

## 3. Prever o lugar final (88 partidas de teste)

Cada candidato é o território calibrado **mais uma correção aprendida** (MLP 256-128) que começa em zero: antes de
treinar é exatamente o território. Erro quadrático no lugar final (menor = melhor), diferença contra o território
calibrado com intervalo de 95% (reamostrando partidas), e "ordem dos pares": de dois riders na mesma posição, quantas
vezes o valor mais alto é o de quem acabou à frente.

| valor da folha | erro | contra o calibrado | ordem dos pares |
|---|---|---|---|
| território (o de hoje) | 0,0623 | +0,0021 | 0,714 |
| território calibrado | 0,0602 | — | 0,714 |
| + correção: básicos | 0,0489 | −0,0113 [−0,0121; −0,0105] | 0,722 |
| + correção: básicos + tampões | **0,0478** | **−0,0124** [−0,0132; −0,0117] | **0,727** |
| + tampões dos adversários | 0,0477 | −0,0124 | 0,727 |
| + passado recente | 0,0477 | −0,0125 | 0,727 |

- O ganho existe em todas as fases: turnos 0–50 0,111 → 0,094, 50–150 0,109 → 0,092, 150–300 0,090 → 0,079,
  300+ 0,033 → 0,022.
- **Os básicos dão ~90% do ganho;** os tampões o resto. Os tampões dos adversários e o passado recente não
  acrescentam nada, também nas partidas com riders de força diferente (33 de teste), onde o passado podia mostrar
  quem joga pior.
- Numa primeira versão também se testou a janela 15×15 à volta da cabeça e o tabuleiro inteiro em blocos 8×8: não
  ajudaram (`results/fit_with_threat_features.json`).
- **Riders prestes a morrer** (as posições dos 30 turnos antes de um rider cair cedo, 5 264 posições): o valor
  aprendido é menos otimista do que o território (+0,011 contra +0,016; `collapse.py`, `results/collapse.json`).

Com tampões **locais** (só até 30 passos da cabeça, muito mais baratos no início do jogo; `relocal.py`): erro
0,0480.

## 4. Custo na procura

O valor aprendido corre dentro da procura (`agents/mcts/value.py`, Numba; os factos são exatamente os do treino,
verificado em 10 024 posições). Pelo caminho, o enchimento do território, a rede de jogadas e a procura de tampões
ficaram mais rápidos, **com resultados idênticos**, e isso serve todos os agentes MCTS, o de hoje incluído. Por
iteração da procura (portátil livre, um núcleo):

| turno | território antes | território agora | básicos | tampões |
|---|---|---|---|---|
| 10 | 178 µs | 117 µs | 127 µs | 395 µs |
| 150 | 179 µs | 118 µs | 134 µs | 427 µs |
| 400 | 81 µs | 51 µs | 72 µs | 111 µs |

O que mudou: o enchimento usa tipos pequenos (int16/int8), paredes marcadas no próprio mapa de distâncias e conta o
território durante o enchimento (1,6× mais rápido); a camada da rede deixou de criar uma matriz temporária por
entrada (8,7 → 3,2 µs por avaliação); a procura de tampões só guarda dados das células que alcança.

## 5. Partidas emparelhadas (1 s por jogada, 17 riders)

Todas as variantes usam a mesma rede (`net1`) para escolher jogadas e mover os adversários próximos; só muda o valor
das folhas. Diferença de lugar médio contra o território na mesma partida (> 0 = a variante ficou à frente),
intervalo de 95%:

| variante | execução 1 (portátil, 24 partidas, 5 lugares cada) | execução 2 (desktop, 24 partidas, 4 lugares cada) |
|---|---|---|
| básicos | +0,15 [−0,85; +1,15] | **−1,81 [−3,44; −0,17]** |
| tampões | +0,37 [−0,75; +1,49] | −0,68 [−2,31; +0,96] |
| tampões locais | — | −0,12 [−1,71; +1,47] |

Nenhuma variante ganha. Os tempos estiveram certos (1 jogada acima de 1 s em ~200 000 por execução).

**Porque é que prever melhor não chega** (explicações possíveis, **não medidas**):
1. A procura precisa de ordenar bem as jogadas irmãs, não de acertar no nível; o ganho em ordenar riders foi pequeno
   (+0,013).
2. O valor aprendeu em posições de partidas reais e avalia posições imaginadas no fundo da árvore.
3. A `net1` aprendeu a imitar uma procura avaliada pelo território: aponta para as jogadas de que o território
   gosta. Com outro valor nas folhas, as duas puxam em sentidos diferentes.

## 6. Em curso

Testar a explicação 3: partidas geradas com a `net1` + tampões locais nas folhas, uma rede de jogadas treinada nelas
(N1V, só nessas partidas e com as gerações 1 e 2), e partidas emparelhadas: `net1` + território contra `net1` +
tampões locais contra N1V + tampões locais.

## 7. Reproduzir

- `dataset.py` (factos e alvos), `fit.py` (os candidatos e as pontuações), `collapse.py` (riders prestes a morrer),
  `relocal.py` (tampões locais), `export_value.py` (os ficheiros `agents/mcts/weights/value_*.npz`).
- Na procura: `MCTS_VALUE=agents/mcts/weights/value_plugs.npz` (e `MCTS_VALUE_B`, ... para `play_b`, ...) com uma rede
  em `MCTS_NET`. Na geração: `generate.py --value`.
- As partidas emparelhadas estão no arquivo, origens `leaf-value/run1` e `leaf-value/run2`;
  `../2026-11-09-gen3-recipe/paired_report.py` dá as tabelas (`results/paired_run*.txt`).
