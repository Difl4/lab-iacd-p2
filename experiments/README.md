# Experiências

Cada pasta é uma experiência: os scripts como correram, os resultados (pequenos, ou comprimidos), um `README.md` com
a pergunta e os números, e quase sempre um `report.html` com as conclusões explicadas em partidas reais animadas
(abrir no browser a partir do clone; o GitLab mostra o HTML como código). As animações usam
[`gameview.py`](gameview.py), que refaz qualquer partida guardada a partir das jogadas.

## O agente MCTS em duas linhas

`play()` (o `play.py` da raiz chama `agents/mcts/play.py`) procura ~1 s em 8 árvores, uma por núcleo, guiadas por uma
rede pequena (janela 15×15 à volta do rider → MLP 256-128 → jogada + valor); quando fica isolado, deixa de procurar e
enche a região com o solver. A rede treina-se por **Expert Iteration**: a procura joga partidas contra si própria, a
rede aprende a imitar as jogadas da procura, e a rede nova guia a procura da geração seguinte. Detalhes em
[`agents/mcts/README.md`](../agents/mcts/README.md).

**Estado:** a `net1` está submetida (1.º na execução semanal 1). A geração 3 está em preparação: a sua receita
decide-se em `2026-11-09-gen3-recipe`.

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
| [`2026-11-09-gen3-recipe`](2026-11-09-gen3-recipe) | a receita da geração 3 | **a decorrer** | a igual custo, 800 em todas as jogadas fica; execuções 3, 4 e o fatorial em fila |
| [`2026-11-09-weekly-run1`](2026-11-09-weekly-run1) | a primeira execução semanal da equipa docente | terminada | 1.º de 6; as derrotas vêm de ficar isolado cedo numa região pequena |
| [`2026-11-10-life-leaf`](2026-11-10-life-leaf) | uma folha que ordena os riders pelo tempo de vida esperado (célula disputada = metade de uma selada) joga melhor, com 6 riders? | terminada | sela 145 turnos mais cedo, mas o lugar fica igual (−0,01 [−0,42; +0,41]); fica como opção `MCTS_LEAF=life` |
| [`2026-11-10-puct`](2026-11-10-puct) | a constante do PUCT (1,0 desde o início) joga melhor a 0,5 ou a 2,0, com 6 riders? | terminada | igual: −0,05 [−0,58; +0,48] e −0,09 [−0,64; +0,46] lugares; fica 1,0 |

## O que está a correr (nos dois PCs, sozinho)

1. Execução 3: rótulos de fuga contra a mesma rede sem rótulos.
2. Execução 4: que rede gera a geração 3 (`net1`, sem rótulos, + fuga, + fuga e fecho).
3. O fatorial, gerado pela rede escolhida: "Mais procura" contra "Mais partidas", com e sem 25% de tabuleiros
   alternativos.

As regras de decisão estão escritas no README de `2026-11-09-gen3-recipe` e foram fixadas antes dos resultados.

## Perguntas em aberto (onde dá jeito ajuda)

- **Auto-fechos:** 4,5 por partida a rede fecha-se numa bolsa ao lado de uma zona maior mas disputada. Quais são
  erros? Precisa do teste de fuga com adversários (`2026-11-08-mistake-finder`).
- **Armadilhas falhadas:** o espelho do detetor de erros: posições em que a nossa rede podia ter fechado um
  adversário e não fechou.
- **Custo do detetor por partida:** decide se corre em todas as gerações ou em metade.
- **Previsão de território** (`2026-11-08-territory-forecast`): em pausa; a retomar com mais dados ou usada uma vez
  por jogada, na raiz.
- **Aumento de dados por simetria** no treino (espelhar a janela): por fazer, com o teste "a janela de uma partida
  espelhada é a janela espelhada".

## Regenerar os relatórios

`python <pasta>/report.py`. As partidas vêm do arquivo [`data/games`](../data/README.md).
