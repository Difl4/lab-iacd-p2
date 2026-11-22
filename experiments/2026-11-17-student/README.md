# O aluno: um valor aprendido nas folhas da procura (17–20 Nov, trabalho em curso)

**Pergunta.** A procura avalia cada folha pelo território (as células a que chegamos primeiro). Uma rede treinada no
que acontece nas partidas (o nosso lugar 100 e 300 turnos depois e no fim) avalia melhor as folhas?

**Estado: não.** Todas as versões ficaram atrás do MCTS de main em partidas; não está em nenhum agente submetido. O
código de procura que o usa (`agents/mcts/student.py`, a opção `student=` do `_play`) está no repositório,
desligado por omissão.

## O que se fez

- `student.py`: o «aluno», a MLP foveada (janela 15×15, tabuleiro distante em blocos 4×4, cabeças próximas,
  `../2026-11-13-foveated-mlp`) com saídas de valor; `--context` junta o contexto da CNN de raiz
  (`../2026-11-10-root-cnn`, `contexts.py`), `--facts` os 12 factos de espaço (`agents.mcts.value`), `--siblings` os
  filhos de cada jogada (`targets.py`, `test_children.py`).
- `agent.py`: o lugar em partida (a CNN corre noutra thread e é descontada do tempo); `export.py`: os pesos para a
  procura compilada.
- `gate_q.py`, `decide.py`, `gate_report.py`: os critérios antes de jogar (correlação com o território dentro de cada
  posição, castigo a jogadas que entram em bolsas de < 50 células, erro do lugar final abaixo do território) e a
  leitura das partidas.
- `leaves.py`, `leaves_eval.py`, `leaf_feats.py`, `walls.py`, `walls_labels.py`, `map_store.py`: o contexto visto numa
  folha (a CNN de raiz relida ou corrida na folha) e uma cabeça de paredes (que células cada rider vai encher).
- `branch.py`, `build_branches.py`, `table_rider.py`, `fit_profiles.py`: continuações de posições jogadas por agentes
  reais (dados para alvos que não venham da nossa procura) e adversários com o perfil de cada equipa do staff.
- `deps.py`: carrega o `train.py` da CNN de raiz e o da rede de tabuleiro inteiro, cada um com o seu nome.

## Resultados (partidas emparelhadas, 1 s, uma árvore por lugar; lugares ganhos ao MCTS, 95%)

| versão | partidas | resultado |
|---|---|---|
| primeiro aluno, com contexto | 13 | −6,21 [−7,60; −4,81] |
| + factos + irmãos, contexto a cada 10 turnos (u4ctxfs) | 12 | −3,77 [−5,34; −2,21] |
| + factos + irmãos, sem contexto (u4fs), mesmas sementes | 12 | +0,14 [−1,34; +1,62] |
| contexto no CPU a cada 2 turnos; u4fs na mesma partida | 12 | −2,22 [−3,94; −0,49]; u4fs −2,29 |
| contexto de cada turno (u4ctxfs_pt); u4fs na mesma partida | 72 | −1,95 [−2,57; −1,32]; u4fs −1,42 [−2,12; −0,71] |
| alvos de continuações jogadas (r1); u4fs na mesma partida | 12 | −1,15 [−2,75; +0,45]; u4fs −0,69 |

As partidas estão no arquivo (fontes `student/*`); `report.html` (`python report.py`) mostra as tabelas e partidas
animadas.

Fora das partidas o aluno prevê o lugar final melhor que o território (erro 0,0737 contra 0,0785) e castiga as
bolsas, mas nenhuma folha (nem o território) acompanha a preferência entre irmãos de uma procura de 800 iterações
(`gate_q.py`), e o aluno custa ~0,7× as iterações. O caminho em aberto era alvos que não venham da nossa própria
procura (as continuações de `branch.py`).

Os testes (`test_*.py`) que precisam de jogos ou modelos guardados fora do repositório saltam quando não os encontram.
