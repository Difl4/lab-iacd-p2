# A família minimax: o que fizemos e como trabalhámos

10 de dezembro de 2026

## Resumo

Construímos 21 agentes minimax, cada um igual ao anterior com uma única mudança. Os melhores (`mm_brs`, `mm_maxn`,
`mm_brs_fast`) jogam ao nível do agente submetido em partidas com poucos riders, mas ficam atrás dele no campo de 16:
com 8 lugares de cada, o `mm_brs_fair` acabou 2,69 lugares atrás [1,31; 3,88].

O minimax nunca foi submetido. Serviu de termo de comparação para o MCTS e para perceber o que custa procurar contra 15
adversários em 1 s. A principal descoberta foi o motivo por que perde: em 96–100% das partidas acaba fechado numa
região, e em 60–68% foi a sua própria jogada a fechá-la. Nenhuma das variantes que vieram depois (avaliações novas,
redes, jogadas simultâneas, vários núcleos) jogou melhor de forma mensurável.

Todas as variantes seguiram o mesmo método: uma mudança de cada vez, com fonte citada, um teste que prova que sem a
mudança joga igual ao anterior, e partidas emparelhadas para decidir se fica.

## Porque é difícil fazer minimax no Tron a 16

O minimax clássico é para dois jogadores que jogam à vez. O nosso jogo tem três diferenças, e cada variante é uma
resposta a uma delas.

- **Muitos adversários.** Cada rider tem 3 jogadas. Uma ronda em que todos os 15 adversários ramificam tem
  3^15 ≈ 14 milhões de combinações. Em 1 s não se vê nem uma ronda completa. Por isso cada variante escolhe *quais*
  adversários entram na procura e como.
- **Jogadas simultâneas.** No Tron todos se movem ao mesmo tempo. O minimax faz-nos jogar primeiro e deixa o adversário
  responder sabendo a nossa jogada. É uma hipótese pessimista: perto de um adversário, qualquer célula disputada parece
  perdida.
- **Pouco tempo e um tabuleiro grande.** Usamos 0,75 s por jogada para deixar folga ao limite do torneio. Cada folha é
  avaliada com um BFS de território sobre 16 384 células (~80 µs), por isso o melhor que conseguimos foram 2 a 4
  rondas de profundidade.

Uma ronda é uma jogada nossa e uma resposta dos adversários. Ao longo do documento, é a unidade de profundidade.

## As peças que todas as variantes partilham

As variantes diferem na forma de tratar os adversários. A partir do `mm_ordering`, todas partilham estas cinco peças.

| Peça                                  | O que faz                                                                                                                                                          | Porquê                                                                                                                             |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| Avaliação das folhas: território    | Conta as células a que chegamos primeiro do que qualquer outra cabeça viva (Voronoi por BFS). A nota é o nosso território menos o dos adversários da procura. | É barata (~80 µs) e é a mesma folha do MCTS, por isso os dois agentes comparam-se só pela procura.                              |
| Vitória e derrota com data            | Perder vale −WIN menos as rondas que faltavam; ganhar, +WIN mais as rondas que faltavam (`mm_delay_loss`).                                                      | Sem isto, quando todas as jogadas perdiam, valiam o mesmo e o agente batia logo. Aguentar mais dá tempo ao adversário para errar. |
| Alfa-beta                              | Salta os ramos que já não podem mudar a decisão (`mm_alphabeta`).                                                                                             | A mesma jogada com menos posições avaliadas.                                                                                      |
| Aprofundamento iterativo + ordenação | Procura 1 ronda, depois 2, 3… até acabar o tempo. Em cada profundidade, experimenta primeiro a melhor jogada da anterior (`mm_iterative`, `mm_ordering`).    | Responde sempre a tempo. A ordenação poupa 55–65% das posições e dá +0,6 rondas (3,3 → 3,9 em 0,75 s).                       |
| Enchimento quando isolado              | Quando nenhum adversário toca a nossa região, deixa de procurar e usa o *solver* de fim de jogo partilhado com o MCTS (`mm_fill`).                           | Isolado, o que os outros fazem já não importa. O *solver* decide em ~1 ms o que a procura levava 0,75 s a decidir pior.         |

A folha é o ponto fraco destas peças. O território soma todas as células alcançáveis, mesmo as de duas salas das quais
só se pode encher uma. Era a nossa principal suspeita para o minimax se fechar sozinho. Mudar a folha não resolveu (ver
«O que tentámos e não funcionou»).

## As variantes

As variantes formam uma árvore. Os primeiros oito agentes estão em cadeia e montam a base comum. Depois a família
divide-se conforme o modo de tratar os adversários: o ramo paranoico/max-n e o ramo Best-Reply Search. O `mm_brs_fast`
foi a base de todo o trabalho a partir de 24 de novembro.

```mermaid
flowchart LR
    subgraph base["Base comum, em cadeia"]
        direction TB
        minimax["minimax · 1 adversário, 1 ronda"] --> ab["mm_alphabeta · poda alfa-beta"]
        ab --> it["mm_iterative · 1, 2, 3… rondas"]
        it --> dl["mm_delay_loss · morrer tarde"]
        dl --> par["mm_paranoid · equipa de 2"]
        par --> pall["mm_paranoid_all · todas as cabeças"]
        pall --> fill["mm_fill · solver se isolado"]
        fill --> ord["mm_ordering · ordenação"]
    end
    subgraph ramo_p["Ramo paranoico e max-n"]
        table["mm_table · outros pela tabela"] --> maxn["mm_maxn · max-n, sem poda"]
        maxn --> off["mm_offensive · ataca o líder"]
        mpmix["mm_mpmix · BRS, max-n ou ofensivo, conforme o líder"]
    end
    subgraph ramo_b["Ramo Best-Reply Search"]
        brs["mm_brs · todos os adversários"] --> fast["mm_brs_fast · Numba, faz e desfaz"]
        brs --> brst["mm_brs_table · tabela e corte"]
        subgraph var["Variantes do mm_brs_fast: nenhuma melhor"]
            fair["mm_brs_fair"]
            cham["mm_brs_chambers"]
            val["mm_brs_value"]
            opp["mm_brs_opp"]
            sm["mm_brs_sm"]
            bpar["mm_brs_par"]
        end
        fast --> var
    end
    ord --> table
    ord --> brs
    maxn -.-> mpmix
    off -.-> mpmix
    fast -.-> mpmix
    style fast stroke-width:3px
```

*Seta: o agente seguinte muda uma só coisa. Tracejado: o MP-Mix escolhe entre estas procuras.*

A diferença entre os ramos está em quem entra na procura e no que se supõe que cada adversário quer:

| Agente              | Quem entra na procura                                                                                  | O que cada adversário quer                                                       | Fonte                              |
| ------------------- | ------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------- | ---------------------------------- |
| `mm_paranoid_all` | Nós e os 2 adversários mais próximos; os outros ficam parados                                       | Prejudicar-nos, todos juntos (paranoico)                                          | Sturtevant 2003                    |
| `mm_table`        | Igual, mas os outros movem-se pela jogada mais provável da tabela dos hábitos das outras equipas     | Prejudicar-nos                                                                    | Sturtevant 2003; tabela da equipa  |
| `mm_maxn`         | Igual ao `mm_table`                                                                                  | Maximizar o seu próprio território (não morre só para nos matar)              | Luckhardt & Irani 1986; Sturtevant |
| `mm_offensive`    | Igual ao `mm_maxn`                                                                                   | O seu território; e nós jogamos para prejudicar o líder                        | Zuckerman et al. 2009              |
| `mm_brs`          | Todos os adversários vivos, mas só um ramifica de cada vez; os outros fazem a primeira jogada segura | Prejudicar-nos                                                                    | Schadd & Winands 2011              |
| `mm_brs_fast`     | Igual ao `mm_brs`, compilado em Numba                                                                | Prejudicar-nos                                                                    | Schadd & Winands 2011              |
| `mm_mpmix`        | Muda de jogada para jogada                                                                             | Paranoico se lideramos, ofensivo se um adversário lidera, max-n nos outros casos | Zuckerman et al. 2009              |

O BRS foi o que permitiu incluir todos os adversários. Com k adversários, o nó dos adversários tem 3k ramos em vez de
3^k: com 7 adversários, 21 em vez de 2 187.

## Resultados

Entre si, as variantes empatam. Jogadas nas mesmas 200 partidas, as sete versões do `mm_paranoid_all` ao `mm_brs`
ficaram entre 3,84 e 4,14 de lugar médio, todas com intervalos sobrepostos. Só o `mm_offensive` se separou, em último.

Lugar médio e IC 95%, 200 partidas de 8 riders em 128², 0,25 s por jogada (1 = ganhou, 8 = último;
[`experiments/2026-11-17-mm-all-versions`](../../experiments/2026-11-17-mm-all-versions)):

| Agente              | Lugar médio | IC 95%       |
| ------------------- | ------------ | ------------ |
| `mm_brs`          | 3,84         | [3,58; 4,09] |
| `mm_table`        | 3,88         | [3,62; 4,15] |
| `mm_paranoid_all` | 4,00         | [3,76; 4,25] |
| `mm_ordering`     | 4,08         | [3,80; 4,34] |
| `mm_maxn`         | 4,08         | [3,83; 4,33] |
| `mm_brs_table`    | 4,10         | [3,83; 4,38] |
| `mm_fill`         | 4,14         | [3,85; 4,41] |
| `mm_offensive`    | 7,87         | [7,77; 7,96] |

A 0,25 s, o `mm_maxn` e o `mm_offensive`, sem alfa-beta, veem menos rondas do que veriam a 1 s. Por isso este teste
favorece um pouco os outros.

Contra o MCTS, o resultado depende do tamanho do campo. Em tabuleiros pequenos (32² a 64², 6 riders, 180 jogos), o
`mm_ordering` não se distinguiu dos MCTS com rede. No campo de 16 riders em 128² a 1 s, com 12 cópias do agente
submetido e 4 minimax, o MCTS ganhou os 10 jogos:

| Agente                      | Lugar médio (de 16) |
| --------------------------- | -------------------- |
| MCTS submetido (12 cópias) | 7,61                 |
| `mm_brs`                  | 8,70                 |
| `mm_maxn`                 | 9,40                 |
| `mm_mpmix`                | 11,90                |
| `mm_offensive`            | 14,65                |

O `mm_brs` e o `mm_maxn` não se separaram do MCTS com 10 jogos. Noutro teste, com 8 `mm_brs_fair` e 8 agentes
submetidos a 1,5 s, o minimax ficou 2,69 lugares atrás [1,31; 3,88] e perdeu os 4 jogos.

**Como acabam.** Em 327 partidas repetidas a partir das jogadas guardadas, 96–100% dos riders minimax acabaram fechados
numa região. Em 60–68% dos casos foi a própria jogada a fechar a última passagem, por volta do turno 340 (o MCTS, 516),
numa região de ~1 100 células. Em 90–96% desses fechos havia uma jogada que deixava a região aberta, com 3 500–4 800
células.

## O que tentámos e não funcionou

Depois do `mm_brs_fast`, nenhuma das variantes jogou melhor do que ele. Cada linha é uma experiência completa em
`experiments/`, com a diferença emparelhada contra o `mm_brs_fast` (lugares; positivo = melhor).

| Ideia                       | Agente              | O que muda                                                                                                                                     | Resultado                                                                                                     |
| --------------------------- | ------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| Folha que vê salas         | `mm_brs_chambers` | Parte o território em câmaras: de duas salas, só se conta a que dá para encher.                                                            | −0,42 [−1,35; +0,65] a 0,25 s. Custa ~4× o território e perde ~0,6 rondas.                                |
| Não largar a fronteira     | `mm_brs_fair`     | Bónus por tocar na fronteira enquanto temos menos do que a parte justa.                                                                       | +0,10 [−0,11; +0,32] à profundidade 1 (200 jogos). Não atrasa os fechos.                                   |
| Folha aprendida             | `mm_brs_value`    | Uma rede prevê o lugar final, em vez do território. Várias versões: rede do MCTS, rede nova, RootStrap, comparação entre irmãs, DAgger. | Todas atrás: de −0,14 a −0,92. A rede prevê melhor, mas não ordena melhor as 3 jogadas.                  |
| Prever os adversários      | `mm_brs_opp`      | Uma rede diz que jogada faz cada adversário que não ramifica. Acerta 45% das viragens (3% antes).                                            | +0,07 [−0,11; +0,24] à profundidade 1 (400 jogos); −0,08 [−0,42; +0,26] a tempo.                          |
| Tabela dos hábitos + corte | `mm_brs_table`    | Os adversários jogam a jogada mais provável e só experimentam as prováveis. Chega 1,6 rondas mais fundo.                                   | −0,57 [−1,11; −0,03] contra o `mm_brs`: mais fundo e pior.                                               |
| Jogadas simultâneas        | `mm_brs_sm`       | Uma matriz nossas jogadas × respostas, resolvida como jogo de soma zero (Nash).                                                               | 0,00 [−0,23; +0,24] em Nash; −0,31 [−0,55; −0,07] pesada pela rede.                                       |
| Vários núcleos            | `mm_brs_par`      | YBWC: os ramos irmãos repartidos pelos núcleos, 2,6–2,8× mais rápido.                                                                     | Vai de 2,30 a 2,87 rondas, mas perde: −2,25 (4 jogos) e −1,0 [−2,6; +0,6] (5 jogos). Ainda a correr.       |
| Atacar o líder             | `mm_offensive`    | Nas nossas jogadas escolhe o pior para o adversário com mais território.                                                                     | Último em 191–199 de 200 jogos. 88% morriam contra um rasto. Corrigido, ficou em 14,65 de 16 entre 12 MCTS. |

A lição comum: ir mais fundo ou prever melhor não chegou para jogar melhor. Fizemos uma verificação final: jogámos cada
jogada até ao fim. Nas posições em que o território hesita, o resultado é quase aleatório, e os gargalos em que nos
fechamos não são erros que a folha consiga ver.

## Como trabalhámos

Cada variante passou pelos mesmos seis passos. O objetivo era que qualquer diferença nas partidas viesse de uma só
mudança, e que essa mudança tivesse uma fonte.

1. **Ler antes de escrever.** Cada ideia vem de uma fonte (AIMA, Sturtevant, Schadd & Winands, Zuckerman et al.,
   Saffidine et al., o post-mortem do a1k0n, a Chess Programming Wiki), lida e citada com a secção e a página no README
   do agente. Quando uma regra é nossa, o README diz «sem fonte».
2. **Uma pasta por agente, uma mudança por pasta.** Cada `agents/mm_*` importa o anterior e muda uma coisa. O README
   começa quase sempre por «O `<anterior>`, mas…».
3. **Provar que nada mais mudou.** Cada agente tem um teste que desliga a mudança e confirma que joga exatamente como o
   anterior: a mesma jogada e o mesmo valor, em dezenas de posições. Por exemplo, o `mm_alphabeta` dá a mesma jogada
   que o `minimax` em 60 posições, com menos posições avaliadas.
4. **Duas versões idênticas do código.** As funções de tabuleiro existem em Python legível (`tron/standard/`) e
   compiladas em Numba (`tron/optimized/`). Um teste garante que dão o mesmo resultado.
5. **Partidas emparelhadas.** A mesma semente joga-se duas vezes, uma com a versão antiga e outra com a nova no mesmo
   lugar, e mede-se a diferença de lugar com IC de 95%. Uma variante só conta como melhor se o intervalo excluir o
   zero. Para testar muitas ideias depressa, jogávamos primeiro a 0,25 s ou à profundidade 1 e só depois a tempo real.
6. **Uma experiência por pergunta.** Cada uma tem uma pasta em `experiments/` com a pergunta, os *scripts* como
   correram, os resultados e as partidas, e entra na tabela de `experiments/README.md`. Um resultado negativo fica
   registado como os positivos.

O passo 5 foi o que mais decisões mudou. Com poucos jogos, o `mm_maxn` pareceu à frente do `mm_brs` (24 jogos) e
depois atrás (48). Aos 200 jogos, a diferença era −0,24 [−0,62; +0,14]: era ruído.

## O que aprendemos e proposta para o relatório

Três lições do minimax que o relatório pode usar:

- **O modelo dos adversários pesou menos do que esperávamos.** Paranoico, max-n e BRS deram o mesmo lugar médio a
  0,25 s. A diferença para o MCTS está noutro sítio.
- **O minimax perde por se fechar, e fecha-se cedo.** Fecha-se por volta do turno 340, contra 516 do MCTS. Em 90–96%
  desses fechos havia uma jogada que deixava a região aberta, com cerca de 4 000 células contra ~1 100.
- **Mais profundidade não é mais força.** O `mm_brs_table` e o `mm_brs_par` foram mais fundo e jogaram pior.

**Pergunta em aberto.** O relatório diz «o melhor minimax (paranoico) em 8,77» no torneio interno, e logo antes diz que
o mais forte é o `mm_brs_fast`. Não encontrei de onde vem o 8,77 nem qual dos paranoicos jogou. Confirmar antes de
mexer nessa frase.

**Proposta para os resultados** (substitui a última frase do parágrafo «Linhas de base», linhas 219–220):

```latex
Entre si, a 0,25\,s e com 8 lugares, as sete versões do paranoico ao BRS não se distinguiram (lugar médio
3,84--4,14, 200 partidas). Nos minimax, 96--100\% das mortes são por ficar fechado numa região, e em 60--68\%
foi a própria jogada a fechá-la, por volta do turno 340 (o MCTS, 516), quase sempre com uma jogada aberta
disponível. Nem uma folha que vê salas, nem um bónus à fronteira, nem folhas aprendidas mudaram isto.
```

Com isto, o «O que não funcionou» pode perder a referência às folhas aprendidas do minimax, que passa para aqui.
