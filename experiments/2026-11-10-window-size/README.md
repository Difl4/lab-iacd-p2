# Tamanho da janela da rede de jogadas

**Pergunta.** A rede vê uma janela de 15×15 à volta da cabeça. No piloto (58 partidas) só se compararam 15 e 31, e
31 perdeu por sobreajuste. Com ~5× mais dados, uma janela maior (ou menor) ajuda?

**Método.** A mesma rede (MLP 256-128, 5 épocas, política só de procuras com 800+ iterações) treinada nas gerações
1 e 2 do ciclo (300 partidas) com a janela cortada a 11, 15, 21 e 31 (as partidas guardam 31×31). Duas medidas:

1. **Imitação:** concordância com a jogada da procura que gerou os dados, em 225 000 posições de partidas de teste.
2. **Qualidade:** concordância com a jogada do **agente do torneio** (`net1`, 8 árvores, adversários a ≤ 7 movidos
   pela rede, 8 × 4 000 iterações, ~1 s com o código atual), em 150 posições disputadas (rider não isolado, ≥ 2
   jogadas livres) de partidas que nenhuma das redes viu (`leaf-value/run1`), cada uma procurada 2 vezes
   (`reference.py`, `compare.py`).

## Resultados

| janela | imitação | qualidade (150 posições) | turnos 0–150 | 150–400 | 400+ |
|---|---|---|---|---|---|
| 11×11 | 84,7% | 86,7% [81,3; 92,0] | 75,5% | 90,7% | 96,2% |
| **15×15** | **85,6%** | 85,3% [79,3; 90,7] | 73,5% | 89,3% | 96,2% |
| 21×21 | 85,4% | 86,0% [80,0; 91,3] | 73,5% | 90,7% | 96,2% |
| 31×31 | 85,2% | 84,7% [78,7; 90,0] | 73,5% | 88,0% | 96,2% |
| `net1` (15×15, piloto + geração 1) | — | 84,0% [78,0; 89,3] | 69,4% | 89,3% | 96,2% |

- **O tamanho da janela não faz diferença mensurável.** Contra a 15, nas mesmas posições: 11 +1,3 [−1,3; +4,7],
  21 +0,7 [−1,3; +3,3] (uma posição), 31 −0,7 [−3,3; +2,0] pontos. Cada rede foi treinada uma vez; no piloto, duas
  sementes da mesma rede diferiam 0,3.
- A referência é guiada pela `net1` (janela 15), o que favorece a 15; mesmo assim a 15 não ficou à frente.
- **A abertura é onde todas erram mais** (~70–75% nos primeiros 150 turnos, 96% no fim).
- Fica a 15: nada favorece outra, e uma janela maior custa mais por nó.

## Para o futuro: a rede escolhe para onde olhar

Se um quadrado de qualquer tamanho dá o mesmo, o ganho tem de vir de *onde* a rede olha: pedaços espalhados pelo
tabuleiro, da forma e no número que precisar, até uma célula longe de nós.

- **Pontos escolhidos à mão** (cabeças, tampões, bordas do território, pontos ao acaso) são baratos, mas só
  encontram o que já sabemos procurar.
- **Uma CNN que deteta os pontos importantes** pode encontrar o que não sabemos. Em cada nó da procura é cara demais
  (~100 µs por nó; a CNN de previsão a 32² custou ~30 ms), mas uma vez por jogada, na raiz, cabe. **O mapa é de um
  rider**, não do jogo: o tabuleiro visto por ele (centrado na cabeça e virado para a frente, como a janela), e os k
  pontos mais importantes **para a decisão desse rider** (uma passagem que é saída para nós pode ser armadilha para
  outro). Na procura só usam a rede o nosso rider e os adversários a ≤ 7 células (em geral 0–3): poucos mapas por
  jogada. A rede pequena de cada nó olha para janelas pequenas à volta desses pontos e da cabeça; em poucos turnos de
  procura o tabuleiro quase não muda.
- **O difícil é o treino:** escolher k pontos não é diferenciável. Ou relaxações (top-k suave), ou um alvo próprio
  para o mapa: as células que, alteradas, mudam a jogada da procura forte.
- **Os estrangulamentos são um alvo exato e barato:** as passagens estreitas (1, 2 ou 3 células) por onde a região de
  um rider pode ser fechada calculam-se exatamente com o corte mínimo de vértices (fluxo máximo). Os factos do valor
  aprendido só veem tampões de **uma** célula; as armadilhas lentas das nossas derrotas fecham-se em geral por
  passagens mais largas, ao longo de vários turnos. Treinar a CNN a marcar as células do corte mínimo de cada rider
  dá-lhe onde olhar sem precisar da procura forte; a rede pequena olha com detalhe para esses sítios. O próprio corte
  mínimo (quantas células, quanto espaço fica, quem lá chega primeiro) é também um facto em falta para o valor
  aprendido, a calcular na raiz.
- **A medir como aqui:** primeiro contra a jogada do agente do torneio em posições nunca vistas, depois em partidas.
  A abertura (~70–75% de concordância) é onde há mais a ganhar.

## Ficheiros

- `reference.py` (posições e jogadas de referência), `compare.py` (a tabela).
- `results/`: `reference.jsonl`, `compare.txt`, `train_crop*.txt` (o treino de cada janela).
