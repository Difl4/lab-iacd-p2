# mm_mpmix

**MP-Mix** (Zuckerman, Felner & Kraus 2009, §3, Algoritmo 1): antes de cada jogada, escolhe qual das três procuras
correr, conforme quem vai à frente.

1. O valor de cada rider é o seu território (as células a que chega primeiro). Comparam-se só **nós e a equipa**, os 2
   adversários vivos mais próximos: são os que as nossas procuras veem e conseguem alcançar. Um rider do outro lado
   do tabuleiro não entra, porque nenhuma procura nossa o pode atacar.
2. `leadingEdge` = a diferença entre os dois melhores.
3. A escolha:
   - **lideramos nós por ≥ `TD`** → **paranoico**: o `mm_brs_fast` (Best-Reply Search contra todos os adversários
     vivos). É o paranoico mais forte que temos: +1,21 [+0,57; +1,86] lugares contra o `mm_table` a 1 s
     (`experiments/2026-11-23-mm-vs-mcts-1s`, 7 jogos);
   - **lidera um membro da equipa por ≥ `TO`** → **ofensivo** contra ele: o `mm_offensive`, já com a correção da
     nossa morte (o alvo dele é esse mesmo líder);
   - **nos outros casos** → **max-n**: o `mm_maxn`.

O artigo só compara os dois primeiros porque dois líderes juntos ainda se enfraquecem um ao outro (§3).

**Limiares:** `TD = TO = 200` células para começar, cerca de 10% do espaço justo de um rider em 8. O artigo diz que
dependem do jogo e se afinam (tarefa 10). Infinito desliga um modo; os dois infinitos dão o `mm_maxn` puro, como o
artigo nota. `search.used` conta as jogadas de cada modo, para as experiências.

**O que o artigo encontrou** (§4.1, Hearts): o MP-Mix ganhou mais torneios do que o max-n e o paranoico; o ofensivo
sozinho foi o pior (16% contra ~23% do max-n e 32% do MP-Mix), e os autores só o usam dentro do MP-Mix. O MP-Mix
ganha mais nos jogos em que é fácil prejudicar os outros (Risk mais do que Hearts, §5).

**Detalhes nossos:**

- Cada modo monta o seu estado: no paranoico a equipa é todos os adversários vivos (BRS), no ofensivo e no max-n os 2
  mais próximos com os outros pela tabela. O tempo é o de cada um (0,75 s fixos no BRS, o relógio adaptável nos
  outros).
- A memória da jogada anterior dos riders (`root_prev`, da tabela) só é lida pelo max-n e pelo ofensivo; numa jogada
  paranoica atualiza-se à parte, para a jogada seguinte não a perder.

**Verificação** (`tests/test_mm_mpmix.py`): cada caso escolhe o modo certo; com `TD = TO = ∞` joga como o
`mm_maxn`; joga sempre uma jogada válida. **Por medir:** a arena contra o `mm_maxn`, o `mm_brs`, o `mm_table` e o
`mm_offensive`.

**Fontes.** I. Zuckerman, A. Felner, S. Kraus, "Mixing Search Strategies for Multi-Player Games", IJCAI 2009,
págs. 646–652 (`Referencias Agentes Tron/artigos/Zuckerman-Felner-Kraus_2009_MP-Mix.pdf`); as do `mm_brs`,
`mm_offensive` e `mm_maxn`.
