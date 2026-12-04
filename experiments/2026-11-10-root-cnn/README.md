# Uma CNN na raiz: prever quem fica com o quê (10–12 Nov)

**Pergunta.** Uma rede convolucional que vê o tabuleiro inteiro consegue prever, melhor do que o território de
agora, quem acaba isolado e em que posições difíceis (cortes, armadilhas, fugas) a jogada certa é outra? Se sim,
os seus palpites entram na raiz da procura.

**Resposta: não o suficiente para jogar melhor.** Ordena os riders um pouco melhor do que o território e prevê
melhor os fechos a 30 turnos, mas não acerta mais nas posições difíceis, e o seu sinal não chega à profundidade a
que a procura decide. Nenhuma versão chegou a partidas.

## Resultados

| medida | CNN | território |
|---|---|---|
| ordenar os riders (15–17 vivos), massa a 100 turnos − Voronoi | **+0,013 [+0,011; +0,016]** | 0 (o oráculo: +0,08) |
| ser fechado nos próximos 10 turnos (AUC) | 0,806 | 0,806 |
| ser fechado nos próximos 30 turnos (AUC) | 0,778 | 0,758 |
| 40 fugas confirmadas: a fuga acima da jogada feita | 30/40 (previsão a 100 turnos) | 25/40 (teste de sinal p = 0,27) |
| riders com ≥ 100 células que morrem em 30 turnos (AUC) | 0,717 | 0,742 (células agora) |

- **Cabeças de estrutura** (portas e tampões da região de cada rider, rótulos exatos verificados por força bruta;
  run4) e **cabeças de corte e corrida** (run5): a cabeça de corte ordena 0,76 contra 0,70 do território entre os
  riders da mesma posição, mas **na profundidade da procura não muda nenhuma decisão** (`depthgate.py`: nas 28–29
  fugas, a 5 e 10 turnos, o termo "perdido" dá sempre o mesmo veredicto que o território).
- Treino: 103 364 posições de treino, 13 071 de validação e 23 852 de teste, de 10 em 10 turnos; 8 h por run no PC
  de secretária. Não houve sobreajuste: o erro de treino ficou acima do de validação.

## Porque parou

A porta do passo seguinte (levar a previsão à procura) pedia que a cabeça mudasse decisões à profundidade da
procura, e não mudou. O trabalho seguiu para a MLP foveada na raiz (`2026-11-13-foveated-mlp`,
`2026-11-20-root-prior`), que é barata e entrou no agente.

## Ficheiros

- `build.py`: os ficheiros por partida (quando foi preenchida cada célula, cabeças e direções por turno).
- `train.py`: o treino; `labels.py`: portas e tampões; `cuts.py`: rótulos de corte e corrida.
- As portas: `cutgate.py`, `linegate.py`, `depthgate.py`, `hardcases.py`, `cutdeaths.py`, `cutsize.py`.
- Os testes de cada uma ao lado (`test_*.py`).
