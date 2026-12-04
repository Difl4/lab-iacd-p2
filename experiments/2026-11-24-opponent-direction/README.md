# Um modelo barato de para onde vão os outros riders (24 Nov)

**Pergunta.** A procura sorteia cada jogada dos adversários de uma tabela (`straight_staff_open.json`): P(em frente |
jogada anterior, jogadas livres, parede à frente), com as viragens divididas ao meio. Os adversários simulados ficam
para trás dos reais ([`2026-11-24-margin-calibration`](../2026-11-24-margin-calibration)). Um modelo clássico e rápido
de cada jogada (sem rede) prevê melhor os riders reais, de forma que a procura o possa usar em todas as jogadas
simuladas?

**Resposta: diz quando um rider vira, quase nada para que lado.** Com os factos baratos o ganho sobre a tabela é nulo;
com a reta que o rider já leva, +0,03 nats por decisão; um objetivo lido do tabuleiro inteiro vale pouco mais do que
uma moeda à profundidade das folhas.

## 1. Factos baratos (`decisions.py`, `features.py`, `fit.py`)

`decisions.py` repete as 56 partidas oficiais (9–24 Nov) e guarda todas as decisões em jogo aberto (vivo, ≥ 2 jogadas
livres, não sozinho na sua região) de todos os riders: 174 903. `features.py` dá a cada uma das três jogadas dez
factos baratos (em frente, em frente depois de em frente, estrada à frente, beco, células livres à volta, espaço até 32
e 128 células, mais perto de outra cabeça, células livres numa caixa cinco à frente). `fit.py` ajusta
P(jogada) ∝ exp(w · factos) em 9–13 Nov (56 986 decisões, 20 partidas) e avalia em 16–24 Nov (117 917, 36 partidas);
intervalos por partida.

| 16–24 Nov | log-verosimilhança | acerto (1.ª) | lado da viragem certo |
|---|---|---|---|
| tabela (a procura agora) | −0,6247 [−0,6507; −0,6022] | 0,767 | 0,500 (divide ao meio) |
| modelo, 10 factos | −0,6221 [−0,6499; −0,5981] | 0,770 | 0,579 |
| modelo − tabela | +0,0025 [−0,0019; +0,0068] nats por decisão | | |

Para que lado vira um rider quase não está nestes factos: para o lado com mais estrada à frente em 0,60 das viragens
(por equipa, de 0,47 no TronGame a 0,75 no Tronyaty), para mais células livres à frente 0,59; para longe de uma sala
muito mais pequena 0,98, mas só em 1 227 viragens. Aprender durante o jogo o hábito de lado de cada rider (com um prior
comum que vale 20 viragens) ganha +0,0034 nats por decisão.

Leitura: o que decide para onde vai um rider real é a sua própria procura, não as células ao lado; um modelo barato o
suficiente para cada jogada simulada não o vê.

Repetido a 3 Dez com as decisões guardadas: `results/fit_decisions_v2.txt` (os 10 factos) e
`results/fit_decisions_v3.txt` (secção 2; o intervalo varia um pouco de corrida para corrida, porque é por
reamostragem das partidas: [+0,0250; +0,0357]). A secção 3 (`goals.py`) não foi repetida.

```bash
python decisions.py TRANSCRIPTS.zip decisions.npz
python fit.py decisions.npz [--split 2026-11-14] [--out model.json]
```

## 2. Mais factos: a história do próprio rider, os caminhos dos outros (`features.py` v3)

Juntando a reta que o rider já leva, o lado da sua última viragem, as células livres muito à frente e se uma jogada
entra na estrada de outro rider: modelo − tabela **+0,0303 [+0,0241; +0,0362]** nats por decisão, lado certo 0,613.
Quase tudo vem da reta (há quanto tempo o rider segue em frente, peso +1,86): só com os factos baratos (contadores,
raios, o teste dos caminhos) +0,0272 [+0,0207; +0,0334]; sem a reta, +0,0009. Diz quando um rider vira, quase nada
para que lado. Na margem (`2026-11-24-margin-calibration`), este modelo tira só ~15% do viés.

## 3. Um objetivo lido do tabuleiro inteiro (`goals.py`)

A cada 15 turnos, para cada rider em jogo aberto: o centro do seu território, o centro da sua fronteira com o
território dos outros, a cabeça mais próxima. Fração das suas viragens (com os dois lados livres) nos 15 turnos
seguintes que vão na direção do objetivo:

| objetivo | calculado neste turno | 1–4 turnos antes | 5–9 antes | 10–14 antes |
|---|---|---|---|---|
| o centro do seu território | 0,511 (1 873) | 0,489 | 0,466 | 0,456 (8 789) |
| a sua fronteira | 0,564 (1 259) | 0,549 | 0,528 | 0,506 (6 094) |
| a cabeça mais próxima | 0,547 (1 803) | 0,525 | 0,484 | 0,439 (8 599) |

Um objetivo lido uma vez na raiz é quase uma moeda quando a procura chega às folhas (10–15 turnos abaixo); os riders
afastam-se do centro do seu território (para fora) e, mais tarde, do rider mais próximo.

## O que se fez a seguir

Nada disto entrou na procura: o ganho não pagava o custo. A previsão dos caminhos dos adversários voltou depois com uma
CNN (a cabeça de trilhos, 25 Nov), e a previsão de cada equipa com clones e o `voronoi_greedy`
([`2026-12-01-exploit`](../2026-12-01-exploit)).
