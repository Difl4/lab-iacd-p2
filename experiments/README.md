# Experiências

Cada pasta é uma experiência: os scripts como correram, os resultados (pequenos, ou comprimidos), um `README.md` com
a pergunta e os números, e quase sempre um `report.html` com as conclusões explicadas em partidas reais animadas
(abrir no browser a partir do clone; o GitLab mostra o HTML como código). As animações usam
[`gameview.py`](gameview.py), que refaz qualquer partida guardada a partir das jogadas.

## O agente submetido

`play()` (o `play.py` da raiz chama `submission/`, a cópia lançada por `python -m tron.release`) é o MCTS de
`agents/mcts/sharp.py`. Procura durante 1,5 s numa só árvore que os 8 núcleos partilham. Na raiz, os palpites da
`net1` misturam-se com a **média de 20 MLPs foveadas** (a janela 15×15, o tabuleiro distante em blocos e as cabeças
mais próximas), com mais peso no início da partida (k 1,5 até ao turno 100, a descer até 0,5 no turno 400). Abaixo
da raiz, os palpites vêm de uma dessas MLPs. As folhas avaliam-se pelo território. Os adversários simulados
movem-se por uma tabela de P(em frente) ajustada às jogadas das outras equipas. Quando o rider fica isolado, deixa
de procurar e enche a região com o solver.

**Como chegámos aqui:** Expert Iteration deu a `net1` (`2026-11-09-gen3-recipe`), a tabela dos adversários
(`2026-11-12-opponent-model`), a MLP na raiz e a árvore partilhada (`2026-11-20-root-prior`), e por fim as 20
sementes (`2026-12-03-root-seeds`). Desde 1 de dezembro, cada variante mede-se no campo realista
(`2026-12-01-realistic-field`). **A página [`index.html`](index.html) junta todas as experiências numa só, para
ler de seguida.**

## O que aprendemos (medido)

- **Só as partidas previram as partidas.** As medidas fora do jogo erraram nos dois sentidos: a MLP ensinada nos
  erros quase duplicou as fugas certas (0,28 → 0,52) e ficou em −0,33 ± 1,21 lugares no campo; as 20 sementes
  ganharam só +0,025 no conjunto de referência e 0,89 lugares no campo. O valor aprendido (21% menos erro), a CNN
  na raiz e a cabeça de previsão do AlphaZero previam melhor e não jogaram melhor.
- **O campo tem de se parecer com o torneio.** Com cópias nossas nos outros lugares, o mesmo agente acabou em 6,96
  numa ronda e 8,81 na seguinte. O campo realista imita as 15 outras equipas a partir das transcrições oficiais.
- **O que passou nas partidas:** a `net1` por Expert Iteration, a tabela dos adversários (1,13 lugares ganhos), a
  MLP foveada na raiz com o k ao longo da partida (0,84 ganhos) e a média de 20 sementes (0,89 ± 0,72 ganhos).
- **O tempo conta tanto como a força.** A 2 de dezembro uma versão com PyTorch excedeu o tempo 32 vezes (threads
  a disputar os 8 núcleos) e acabou em 11,6 de lugar médio nesse dia. Cada lançamento passa agora um teste com um
  núcleo ocupado por outro processo.
- **O ruído é grande.** Duas partidas da mesma semente, com o mesmo início e os mesmos adversários, quase não se
  correlacionam (r = +0,09). Ver uma diferença de 0,9 lugares pediu ~160 partidas emparelhadas.

## Por ordem

| pasta | pergunta | estado | resultado |
|---|---|---|---|
| [`2026-11-04-bitboards`](2026-11-04-bitboards) | bitboards contra BFS; Rust contra Numba | terminada | bitboards rejeitados: a partir do turno 100 ficam a 0,5–0,8× do BFS |
| [`2026-11-04-incremental-space`](2026-11-04-incremental-space) | quantas vezes o espaço alcançável é só S − 1 depois de uma jogada | terminada | 99,4% das células tomadas (recontar só 0,6%) |
| [`2026-11-04-rooms-and-solver`](2026-11-04-rooms-and-solver) | que forma têm as regiões isoladas e quão bem as enche um solver | terminada | o solver do fim de jogo do agente |
| [`ranking`](ranking) | todos os agentes numa escala (torneio interno, 17 riders) | atualizado a cada torneio | a `net1` à frente nos jogos completos |
| [`2026-11-08-territory-forecast`](2026-11-08-territory-forecast) | uma rede consegue prever quem fica com que parte do tabuleiro, melhor do que o território de agora? | em pausa | ordena os riders na abertura um pouco melhor (+0,02); o mapa não é melhor; 1,7 s por posição, não cabe na procura |
| [`2026-11-08-training-budget`](2026-11-08-training-budget) | mais procura no treino muda a jogada que a rede imita? | terminada | sim: a concordância com o agente do torneio sobe de ~0,90 (1 600 iterações) para 0,946 (12 800) |
| [`2026-11-08-board-variants`](2026-11-08-board-variants) | que tabuleiros de treino dão mais situações apertadas por cálculo? | terminada | 64²: 3,3× colapsos e 9,6× armadilhas do 128²; rastos reais ~1,9× |
| [`2026-11-08-mistake-finder`](2026-11-08-mistake-finder) | onde erra a nossa rede, e havia fuga? | terminada; continua no ciclo se ajudar | 40 erros com fuga robusta; a rede treinada neles decora-os |
| [`2026-11-09-gen3-recipe`](2026-11-09-gen3-recipe) | a receita da geração 3 | execuções 1–4 terminadas; o fatorial em espera | a `net1` continua a gerar; os rótulos de fuga ficam de fora (N1L contra N1R +0,36 [−0,27; +1,00], 96 partidas) |
| [`2026-11-09-tournament-day1`](2026-11-09-tournament-day1) | o 1.º dia do torneio da equipa docente | terminada | 1.º de 6; as derrotas vêm de ficar isolado cedo numa região pequena |
| [`2026-11-10-tournament-day2`](2026-11-10-tournament-day2) | o 2.º dia do torneio da equipa docente | terminada | 5.º de 8 (lugar médio 4,13); em 3 das 4 partidas isolámo-nos a nós próprios numa região pequena |
| [`2026-11-10-window-size`](2026-11-10-window-size) | uma janela maior ou menor do que 15×15 escolhe melhores jogadas? | terminada | não: 11, 15, 21 e 31 empatam contra a jogada do agente do torneio; a abertura é onde todas erram mais |
| [`2026-11-10-root-veto`](2026-11-10-root-veto) | uma verificação na raiz evita fecharmo-nos a nós próprios? | terminada (offline); partidas por fazer | corrige 15–19 de 40 erros confirmados sem falsos alarmes em 150 posições; não apanha as armadilhas lentas |
| [`2026-11-10-leaf-value`](2026-11-10-leaf-value) | um valor aprendido avalia melhor as folhas da procura do que o território? | parada | prevê o lugar final com 21% menos erro, mas não joga melhor com a `net1`; a procura ficou ~1/3 mais rápida para todos; a continuação (`2026-11-17-student`) também não passou |
| [`2026-11-10-life-leaf`](2026-11-10-life-leaf) | uma folha que ordena os riders pelo tempo de vida esperado (célula disputada = metade de uma selada) joga melhor, com 6 riders? | corrida 1 terminada; a 2 (contra `voronoi_greedy`) por correr | sela 145 turnos mais cedo, mas o lugar fica igual (−0,01 [−0,42; +0,41]); fica como opção `MCTS_LEAF=life` |
| [`2026-11-10-puct`](2026-11-10-puct) | a constante do PUCT (1,0 desde o início) joga melhor a 0,5 ou a 2,0, com 6 riders? | terminada | igual: −0,05 [−0,58; +0,48] e −0,09 [−0,64; +0,46] lugares; fica 1,0 |
| [`2026-11-10-mm-vs-mcts-sizes`](2026-11-10-mm-vs-mcts-sizes) | `mm_fill` e `mm_ordering` contra os MCTS (com e sem rede), em 32², 48² e 64² | terminada | o minimax está ao nível do MCTS com rede (`mm_ordering` não se distingue deles; 180 jogos); a `net1` continua a melhor rede |
| [`2026-11-10-root-cnn`](2026-11-10-root-cnn) | uma CNN na raiz escolhe melhor a jogada nas posições difíceis (cortes, armadilhas)? | parada | ordena os riders um pouco melhor do que o território (+0,013), mas não acerta mais nas posições difíceis nem muda decisões à profundidade da procura |
| [`2026-11-10-whole-board-net`](2026-11-10-whole-board-net) | as amostras e o treino da primeira rede de tabuleiro inteiro | terminada | com a mesma vista empata com a rede da janela (−0,023 [−0,084; +0,035]); continuou na MLP foveada e no AlphaZero |
| [`2026-11-12-opponent-model`](2026-11-12-opponent-model) | como mover os adversários simulados na procura? | terminada: a tabela está no agente submetido | uma tabela P(em frente) prevê as outras equipas muito melhor do que a rede (−0,33 contra −0,65); na procura, +1,13 [+0,61; +1,64] lugares contra o agente de antes (201 de 300 partidas, a leitura de confirmação); a contagem por adversário prevê melhor, nas partidas ainda não se separa da tabela (50) |
| [`2026-11-13-opponent-history`](2026-11-13-opponent-history) | mais história de cada adversário (retas seguidas, lado da última viragem, contagem nesta partida) prevê e joga melhor do que a tabela? | parada | prevê um pouco melhor; nas partidas a contagem não se separa da tabela (−0,01 [−1,33; +1,30], 50 partidas) |
| [`2026-11-13-foveated-mlp`](2026-11-13-foveated-mlp) | uma rede que vê também o tabuleiro distante (grosseiro) e as cabeças mais próximas escolhe melhores jogadas? | terminada | sim, com alvos tirados do valor de cada jogada; é a MLP na raiz do agente submetido |
| [`2026-11-14-alphazero`](2026-11-14-alphazero) | uma rede de tabuleiro inteiro treinada só por self-play (AlphaZero), em 32×32 com 4 riders, aprende a jogar? | parada | a v40 do run6 ganha à melhor rede do run4 (−0,65 [−1,05; −0,23]); contra o MCTS de então, igual em 32×32 e 0,71 lugares atrás em 64×64; 128×128 com 16 riders custa demais (`2026-12-04-future-work`) |
| [`2026-11-17-mm-opponent-table`](2026-11-17-mm-opponent-table) | a tabela dos adversários também melhora os minimax? | terminada | não: `mm_table` contra `mm_ordering` +0,19 [−0,39; +0,80] (127 partidas a 0,25 s); o `mm_brs_table` chega 1,6 rondas mais fundo mas fica atrás do `mm_brs` (−0,57 [−1,11; −0,03]) |
| [`2026-11-17-mm-all-versions`](2026-11-17-mm-all-versions) | todas as versões do minimax desde o `mm_paranoid_all`, nas mesmas partidas (128², 8 riders, 0,25 s) | terminada | os sete primeiros não se distinguem (lugar médio 3,84–4,14, 200 jogos); o `mm_offensive` fica em último |
| [`2026-11-17-kept-space`](2026-11-17-kept-space) | porque guardamos só metade do território do turno 200, e a folha `life`, adversários hostis ou um rollout curto corrigem-no? | parada por futilidade às 127 de 200 partidas | guardamos 0,56 do território do turno 200 (a 1.ª equipa: 0,93); nenhuma variante passa: folha `life` +0,13 [−0,70; +0,93] (guarda 0,63 contra 0,53, mas isola-se mais cedo), hostil −0,50 [−1,33; +0,30], rollout −1,59 [−2,31; −0,89], tudo junto −1,14 [−1,96; −0,30]; falta o root cut sozinho |
| [`2026-11-17-tournaments`](2026-11-17-tournaments) | os torneios da equipa docente de 16 e 17 de novembro | terminada | 1.º de 15 (lugar médio 3,75) e 8.º de 14 (6,75); nas 8 partidas fomos nós que nos isolámos, cedo (turnos 251–497) |
| [`2026-11-17-student`](2026-11-17-student) | uma rede treinada no que acontece nas partidas avalia melhor as folhas da procura do que o território? | parada | não: todas as versões ficaram atrás do MCTS de main em partidas; o código fica no repositório, desligado |
| [`2026-11-20-root-prior`](2026-11-20-root-prior) | a MLP foveada na raiz dá palpites melhores à procura, e como usar os 8 núcleos? | terminada | é o agente submetido, `agents/mcts/sharp.py`: a MLP na raiz (k 1,5 → 0,5) e uma árvore partilhada pelos 8 núcleos |
| [`2026-11-23-mm-deaths`](2026-11-23-mm-deaths) | como acabam os minimax: fechados, choques de cabeças, enchimento? | terminada | 96–100% acabam fechados numa região; 60–68% fecham-se com a própria jogada (turno ~340, região ~1 100, quase sempre do lado mais pequeno); choques de cabeças e enchimento quase não pesam |
| [`2026-11-23-mm-vs-mcts-1s`](2026-11-23-mm-vs-mcts-1s) | `mm_table`, `mm_brs`, `mm_paranoid_all` e `mm_maxn` contra o MCTS submetido, em 128² a 1 s | interrompida (10 jogos; substituída por `2026-11-25-mm-vs-mcts-16`) | 10 jogos: `mm_maxn` 2,50, `mm_brs` 2,85, `mm_paranoid_all` 3,50, `mm_table` 3,65 (MCTS 2,50); 1 em cada 3 confrontos empatado no limite de turnos |
| [`2026-11-25-mm-vs-mcts-16`](2026-11-25-mm-vs-mcts-16) | `mm_mpmix`, `mm_maxn`, `mm_brs` e `mm_offensive` entre 12 MCTS submetidos, 16 riders em 128² a 1 s | terminada | o MCTS ganhou os 10 jogos; `mm_brs` 8,70 e `mm_maxn` 9,40 não se separam dele (7,61); `mm_mpmix` 11,90 (com a tabela de 8 riders do `mm_brs_fast`) e `mm_offensive` 14,65 ficam atrás |
| [`2026-11-24-margin-calibration`](2026-11-24-margin-calibration) | os adversários simulados pela tabela ficam para trás dos reais: uma margem na folha corrige a procura? | parada pela regra de paragem | o viés existe (~0,45 passos por turno simulado, 4,5 a 10 turnos), mas nenhuma das versões ganhou ao `sharp` (melhor: +0,47 [−0,28; +1,22], 48 partidas) |
| [`2026-11-24-opponent-direction`](2026-11-24-opponent-direction) | um modelo barato prevê para onde vão os outros riders melhor do que a tabela? | terminada | diz quando viram (+0,030 nats por decisão, quase tudo pela reta que já levam), quase nada para que lado |
| [`2026-12-01-realistic-field`](2026-12-01-realistic-field) | um campo onde as 15 outras equipas são imitadas a partir das transcrições: o nosso agente fica onde fica no torneio? | terminada | campos com cópias nossas enganavam (o mesmo agente 6,96 numa ronda e 8,81 na seguinte); o campo final é usado nos testes de 1–3 dez., mas é mais fácil do que o torneio (5,79 ± 0,56 contra 6,8–7,0) |
| [`2026-12-01-exploit`](2026-12-01-exploit) | reconhecer durante o jogo quem joga como o `voronoi_greedy` (e as outras equipas, com clones) e contar com isso na procura? | retirado | prevê bem (+0,156 de log-verosimilhança por jogada sobre a tabela), mas joga pior: +0,92 ± 1,22 lugares (58 pares); no torneio de 2 dez. excedeu o tempo 32 vezes |
| [`2026-12-02-field-reverification`](2026-12-02-field-reverification) | o peso do lugar 0,75, a MLP ensinada nos erros e a folha `life`, medidos de novo no campo realista | paradas | nenhuma ganha ao `sharp`: +0,59 ± 1,66 (41 pares), −0,33 ± 1,21 (68), +0,97 ± 2,43 (18) |
| [`2026-12-02-cell-weights`](2026-12-02-cell-weights) | aprender por jogo quanto vale cada célula na folha (células disputadas, distância) | parada | 79 pares sem efeito detetável (teste de declive p = 0,853); os pesos ficaram no ponto de partida |
| [`2026-12-02-mm-chambers`](2026-12-02-mm-chambers) | a árvore de câmaras com battlefront nas folhas do `mm_brs_fast`? | terminada | −0,42 [−1,35; +0,65] a 0,25 s (12 jogos); +0,28 [−0,00; +0,56] à profundidade 1: custa ~4× o território |
| [`2026-12-02-mm-fair`](2026-12-02-mm-fair) | um bónus à fronteira enquanto estamos abaixo da parte justa? | terminada | +0,35 [−0,35; +1,02] a 0,25 s (12 jogos); à profundidade 1, empate: +0,10 [−0,11; +0,32] (200 jogos); não atrasa os fechos |
| [`2026-12-02-mm-fair-vs-mcts`](2026-12-02-mm-fair-vs-mcts) | o `mm_brs_fair` contra o agente submetido, 8 de cada, 16 riders a 1,5 s? | terminada | rank médio 9,84 contra 7,16 do submetido: −2,69 [−3,88; −1,31], atrás nos 4 jogos; com 4 `mm_brs_fast` na mesa (10 jogos, 0,75 s), `mm_brs_fair` contra `mm_brs_fast` −0,36 [−2,49; +1,80], ambos perto do MCTS |
| [`2026-12-03-root-seeds`](2026-12-03-root-seeds) | a média de 20 MLPs treinadas com sementes diferentes, na raiz, joga melhor do que uma? | **no agente submetido** | −0,89 ± 0,72 lugares (163 pares), +114 ± 93 turnos vivos; uma rede destilada delas abaixo da raiz perdeu o ganho |
| [`2026-12-04-future-work`](2026-12-04-future-work) | os dois planos que ficaram por fazer: dados melhores para a MLP e o AlphaZero de tabuleiro inteiro | trabalho futuro | o que medimos, o plano com portas e o custo de cada um |
| [`2026-12-05-mm-learned-leaf`](2026-12-05-mm-learned-leaf) | uma rede que prevê o lugar final, nas folhas do `mm_brs_fast` (DL), afinada pela própria procura (RootStrap, RL) ou por comparação entre jogadas irmãs? E uma rede que prevê os adversários? | concluída (sem ganho) | nenhuma ganha ao território (prof. 1, 200 jogos): rede do MCTS −0,55, rede nova −0,92 (prevê 18% melhor, mas quase não distingue as 3 jogadas), RootStrap −0,46, comparação −0,25 [−0,47; −0,02], ciclo de RL −0,14 [−0,36; +0,09] na 1.ª volta e −0,56 na 2.ª; com 12 números globais a rede não ordena as jogadas melhor do que o território; com a janela 15×15 à volta da cabeça ordena melhor nas posições de teste mas perde −0,92 nos seus jogos, e o DAgger leva-a a −0,52 e −0,50 (2 voltas); jogar cada jogada até ao fim mostra que onde o território hesita o resultado é caos, e que os gargalos não são erros dele; uma rede que prevê os adversários (`mm_brs_opp`) empata à profundidade 1 (+0,07 [−0,11; +0,24], 400 jogos) e a tempo (−0,08 [−0,42; +0,26], 100 jogos); as jogadas simultâneas (`mm_brs_sm`) empatam em `nash` (0,00 [−0,23; +0,24]) e tendem a perder em `table` (−0,18 [−0,40; +0,04]); pesadas pela rede dos adversários perdem (−0,31 [−0,55; −0,07]); a rede treinada à profundidade 1 não prevê o minimax a tempo (74,9%, menos do que a primeira jogada segura); treinada também em jogos a tempo e nos das outras equipas (`opp_mix`) prevê 81% a tempo e 76% nas outras equipas, +0,16 [−0,06; +0,38] à profundidade 1, e a tempo empata como a `opp1` (−0,10 [−0,43; +0,24], 100 jogos) |
| [`2026-12-06-mm-parallel`](2026-12-06-mm-parallel) | o minimax em vários núcleos (YBWC no nó dos adversários da raiz, `mm_brs_par`) vai mais fundo em 0,75 s e joga melhor? | a correr | a profundidade fixa, a mesma jogada e valor que o `mm_brs_fast` em 146 procuras, 2,6–2,8× mais rápido com 4 núcleos; em 0,75 s chega a 2,87 rondas contra 2,30 (8 núcleos; mediana 2 → 3, nunca à 4.ª); os núcleos de eficiência quase não contam; nos jogos perde para o `mm_brs_fast`: −2,25 lugares a 0,75 s (4 jogos, perde todos) e −1,0 a 1,25 s (5 jogos, IC [−2,6; 0,6]) |

## O que está a correr

A versão reduzida do plano de dados (`2026-12-04-future-work`, plano 1): rótulos da procura submetida, à
profundidade do torneio, para metade das decisões pouco claras das 340 partidas de treino (~420 mil), e 20 sementes novas
treinadas com eles. Entra no agente só se ganhar às 20 sementes atuais no campo realista.

## Perguntas em aberto (onde dá jeito ajuda)

- **Auto-fechos:** 4,5 por partida a rede fecha-se numa bolsa ao lado de uma zona maior mas disputada. Quais são
  erros? Precisa do teste de fuga com adversários (`2026-11-08-mistake-finder`).
- **Armadilhas falhadas:** o espelho do detetor de erros: posições em que a nossa rede podia ter fechado um
  adversário e não fechou.
- **Custo do detetor por partida:** decide se corre em todas as gerações ou em metade.
- **Previsão de território** (`2026-11-08-territory-forecast`): em pausa; a retomar com mais dados ou usada uma vez
  por jogada, na raiz.
- **Janela escolhida pela rede** (`2026-11-10-window-size`): em vez de um quadrado fixo, a rede aprende a que pontos do
  tabuleiro atender (cabeças, tampões, bordas, pontos ao acaso longe).
- **Aumento de dados por simetria** no treino (espelhar a janela): por fazer, com o teste "a janela de uma partida
  espelhada é a janela espelhada".

## Regenerar os relatórios

`python <pasta>/report.py`; depois `python experiments/build_pages.py` refaz as páginas das pastas sem relatório
e o `index.html`. As partidas vêm do arquivo [`data/games`](../data/README.md).
