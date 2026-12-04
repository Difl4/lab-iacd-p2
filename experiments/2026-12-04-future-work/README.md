# Trabalho futuro: dois planos que ficaram por fazer (4 Dez)

O agente que entregamos é o MCTS submetido com a média de 20 MLPs na raiz
(`experiments/2026-12-03-root-seeds`, −0,89 ± 0,72 lugares em 163 partidas emparelhadas). Dois planos maiores
ficaram parados. Não por terem falhado, mas porque cada um exige dias de computação antes da primeira resposta, e
o primeiro resultado útil chegaria depois da entrega. Ficam aqui com o que medimos e por onde continuariam.

## 1. Dados melhores para a MLP da raiz

### O que medimos

- **Os rótulos são quase moedas ao ar.** A MLP aprende a jogada da procura de 800 iterações. Em 70% das decisões a
  diferença de valor entre as duas melhores jogadas é menor do que 0,03: aí a procura escolhe quase ao acaso, e a
  rede aprende ruído.
- **A rede aprende os rótulos claros, mas generaliza mal.** Nas decisões claras (diferença ≥ 0,10), a rede
  submetida acerta 0,882 em partidas não vistas. Mais partidas ajudam: treinada até ao fim em 100 partidas fica em
  0,772–0,823, em 340 em 0,842–0,871, com 1 180 em 0,871–0,891.
- **A variância entre sementes pesa mais do que parecia.** 20 redes iguais, só com sementes diferentes, juntas
  ganham 0,89 lugares. Uma só rede treinada para copiar a média delas (concorda com ela em 94% das decisões)
  perdeu o ganho todo quando posta dentro da procura.
- **O conjunto de referência não prevê as partidas.** Ele compara a rede com a jogada de uma procura funda da
  net1. A MLP ensinada nas posições difíceis passou de 0,28 a 0,52 fugas certas nele, e no campo ficou em
  −0,33 ± 1,21 lugares (68 pares). As 20 sementes ganharam só +0,025 nele, e 0,89 lugares no campo. Nenhuma
  melhoria nele passou para as partidas.

### O plano

Cada passo só avança se o anterior passar a sua porta.

1. **Uma medida por resultado.** Repor uma partida real (nossa no campo, ou uma transcrição oficial) até uma
   decisão nossa, forçar cada uma das três jogadas e deixar todos os riders jogarem até o nosso ficar isolado ou
   morrer, com duas sementes por jogada. A jogada boa é a que faz o rider durar mais, contra os riders que
   enfrentamos de facto.
   **Porta:** os resultados têm de ordenar os agentes como o campo os ordenou (submetido, 20 sementes, MLP ensinada,
   rw75).
2. **Rótulos à profundidade de jogo.** Rotular as posições com a procura do agente submetido tal como joga no
   torneio (1,5 s em 8 núcleos), não com a de 800 iterações. Primeiro 10 partidas.
   **Porta:** duas sementes da procura concordam em ≥ 95% das decisões não empatadas.
3. **Re-rotular as decisões pouco claras (843 mil nas 340 partidas de treino), treinar de novo, e partidas no campo.**
4. **Um corretor** treinado onde o resultado e a procura discordam, só se o passo 1 os encontrar com frequência.

### Onde ficou o passo 1

228 ramos em 47 decisões (partidas do campo e transcrições oficiais):

- Em cerca de 1 decisão em 5, uma jogada é claramente pior do que outra: o método distingue jogadas.
- Um ramo varia 244–397 turnos entre sementes, por isso cada jogada precisa de várias.
- Nas partidas do campo, repetir a jogada realmente feita dá ~250 turnos a menos do que a partida real deu. Testámos
  se vem de os riders começarem cada ramo quase sem memória da partida (25 decisões, os riders aquecidos desde o turno 0): o desvio fica em −108 ± 157 turnos a frio e −74 ± 123 aquecido, diferença +34 ± 150. Inconclusivo: com ~400 turnos de variação por ramo, 25 decisões não chegam para separar nenhum dos dois de zero.

### Onde ficou o passo 2

Piloto em 8 partidas de treino, 40 decisões pouco claras cada, cada uma procurada duas vezes à profundidade do
torneio (~35–43 mil iterações, contra as 800 dos rótulos atuais):

- **O rótulo antigo muda muito:** a jogada preferida pelas 800 iterações fica em primeiro na procura funda só em 60%
  das decisões, e só 33% quando a jogada preferida tinha menos de 45% das visitas (o acaso, com três jogadas).
- **Duas procuras fundas concordam muito mais:** 36% das decisões são empates (diferença < 0,005); nas outras 206, a
  mesma jogada em 93,7% ± 3,3% (a porta pedia 95%; seguimos em frente). Todas as discordâncias ficam em diferenças
  de 0,005–0,02 (79% de acordo); a partir de 0,02, 100% de acordo.
- **Uma ideia por testar:** pesar cada rótulo pela probabilidade de duas procuras concordarem com aquela diferença
  (≈ 0,6 nos quase empates, 1 no resto). Ficou fora do primeiro teste no campo para que este mude só os rótulos.

### Custo

~4 000 horas-núcleo no total: 5–6 dias dos nossos dois PCs sem parar. Alugar CPU (algumas centenas de vCPU) passaria
a computação para horas, mas as portas são sequenciais e a primeira (a medida por resultado) tem de passar antes.

## 2. AlphaZero de tabuleiro inteiro

Detalhes em `experiments/2026-11-14-alphazero`.

### Onde ficou

- Self-play puro (procura + rede, nenhuma heurística), a crescer por tamanhos: 32×32 com 4 riders, depois 64×64.
- Na 32×32 aprendeu: a v40 do run6 já era 0,65 lugares melhor do que a melhor rede do run4.
- Contra o nosso MCTS de então (800 iterações): **igual em 32×32** (+0,006 [−0,24; +0,24], 80 partidas) e **0,71
  lugares atrás em 64×64** (+0,71 [+0,28; +1,09], 40 partidas).
- Parado com a melhor rede na v140. As versões seguintes, treinadas quase só em 64×64, pioraram em 32×32 (+0,74).

### O obstáculo: o custo em 128×128 com 16 riders

Medido com a rede do run6:

- **Self-play:** na GPU, 13,6 ms por posição a 128 contra 1,06 a 32. Uma partida de 128/16 leva ~2 h: ~0,5 partidas
  por hora com a GPU do PC de secretária inteira.
- **Avaliação:** uma porta entre duas versões a 128/16 (32 partidas) levaria ~100 h.
- **Em jogo, no CPU:** uma folha para 16 riders custa 1,27 s, acima do tempo de uma jogada.

Ou seja, a rede de tabuleiro inteiro centrada em cada rider não escala para o torneio.

### Por onde continuaria

- Entrada foveada a 128: uma janela em resolução total e a periferia grosseira, como a MLP da raiz.
- Uma só passagem pelo tabuleiro por folha, com uma cabeça por rider (16× menos a 128/16).
- A rede só na raiz em jogo, como prior do MCTS, com a folha barata.
- Menos riders modelados na árvore.
- Os PCs da equipa em self-play através do servidor que já existe (`sp_server.py` / `sp_client.py`).

Porque parou: cada versão precisa de muitas partidas para ser julgada, e chegar a 128/16 exigia primeiro estas
mudanças à rede. Era um compromisso de semanas sem garantia de passar o MCTS a tempo do torneio.

## O que os dois planos ensinam

Medir no jogo é a única coisa que tem previsto o jogo. As medidas fora dele (o conjunto de referência, a
concordância com uma procura) foram baratas e erraram nos dois sentidos. Qualquer continuação deve começar por uma
medida barata que reproduza o que as partidas já mostraram.
