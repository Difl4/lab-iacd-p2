# `space` incremental: quantas vezes basta fazer S − 1?

**Pergunta.** Um agente de procura calcula o espaço alcançável (`space`) em milhares de posições
por jogada, cada uma com um flood fill (3–70 µs). Mas quase sempre uma jogada só tira uma célula à
região: o espaço passa de S a S − 1. Só é preciso recontar quando a célula tomada pode partir a região
em duas. Com que frequência acontece isso em jogos reais?

**A verificação local.** Olha-se para as 8 células à volta da célula tomada. Se as vizinhas livres
(norte, sul, este, oeste) formam no máximo um grupo ligado à volta do anel, tirar a célula não pode
partir nada: S − 1 é exato. Com dois ou mais grupos a região *pode* ter partido (os grupos ainda se
podem ligar mais longe), e faz-se o flood fill. A verificação só erra no sentido seguro: um falso
alarme custa uma recontagem a mais, nunca dá um número errado.

```
sem divisão: um só grupo à volta de X      pode dividir: dois grupos separados

  . . .                                       # . #
  # X .                                       # X #
  # # .                                       # . #
```

**Como.** `split_rate.py` joga os mesmos 10 jogos com seed da experiência dos bitboards (14 riders:
10 `greedy_space` + 4 `safe_random`) e aplica a verificação a cada célula tomada, **uma de cada vez**:
num turno mudam até 14 células, e duas tomadas lado a lado no mesmo turno podem partir uma região que
nenhuma parte sozinha. Uma em cada 10 respostas "não divide" é confirmada com um flood fill no
tabuleiro depois da jogada.

```bash
python split_rate.py        # results/<máquina>.json
```

## Resultados

| turnos | células tomadas | precisam de recontagem | S − 1 exato |
|---|---|---|---|
| 1–99 | 12 356 | 1,5% | 98,5% |
| 100–299 | 18 623 | 1,0% | 99,0% |
| 300–999 | 41 142 | 0,2% | 99,8% |
| 1000+ | 17 075 | 0,2% | 99,8% |
| **todos** | **89 196** | **0,6%** | **99,4%** |

Auditoria: 8865 respostas "não divide" confirmadas por flood fill, 0 erradas. (A primeira versão
julgava todas as células do turno no tabuleiro anterior ao turno e errou 3 vezes em 8867: é por isso
que as células se aplicam uma a uma.)

## Conclusões

- **Num agente de procura vale a pena:** 99,4% das atualizações de `space` passam de um flood fill a
  uma subtração. A recontagem é rara e cai ao longo do jogo, porque um rider quase sempre prolonga o
  próprio rasto (a célula atrás da cabeça já está ocupada).
- Para saber se a célula tomada é da *nossa* região, o agente guarda um mapa com o número da região de
  cada célula e o tamanho de cada região; depois de uma divisão, renumera a parte mais pequena.
- **Não cobre `territory`**: cada jogada muda quem chega primeiro a cada célula em todo o tabuleiro.
- Pouco ganho para redes neuronais que leem a janela (não usam `space`) e nenhum para o `greedy_space`
  atual (3 chamadas por jogada, ~0,1 ms).
- Limites: tabuleiros de agentes simples; agentes fortes cortam regiões de propósito, por isso a taxa
  de recontagem deve ser mais alta. A taxa conta todas as células tomadas, não só as da nossa região, e
  é um limite superior (alguns alarmes não são divisões reais).
