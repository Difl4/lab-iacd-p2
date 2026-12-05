# mm_brs_opp

O [`mm_brs_fast`](../mm_brs_fast) com um **modelo dos adversários**. No nó dos adversários, o BRS experimenta as
três jogadas de um adversário de cada vez, e os outros jogam uma jogada fixa. No `mm_brs_fast` essa jogada é a
primeira que não bate (`first_safe_move`: em frente, se puder). Aqui é a **jogada que uma rede pequena prevê** para
esse rider (o BRS+ de Esser et al.: os adversários que não ramificam jogam a jogada que uma ordenação põe primeiro).
O resto é o `mm_brs_fast`: o adversário que ramifica continua a experimentar as três jogadas, a folha é o território,
e o alfa-beta, o aprofundamento iterativo e a memória dos melhores ramos são os mesmos. Nada é cortado (ao contrário
do [`mm_brs_table`](../mm_brs_table), que também cortava as respostas improváveis).

**A rede** (`weights/opp1.npz`, ou `MM_OPP`): lê a janela 15×15 do rider (rastos, as outras cabeças, as células onde
podem entrar a seguir, rodada para a frente ficar para cima), quantas jogadas livres tem e quantas células livres tem
em frente, e diz qual das jogadas livres faz. MLP 677-128-64-3, treinada em NumPy nos riders de 1 530 jogos de 8
`mm_brs_fast` à profundidade 1 (`experiments/2026-12-05-mm-learned-leaf`, `opp_data.py` e `opp_fit.py`). Nos jogos de
teste (170, nunca treinados):

| | acerta na jogada | acerta nas viragens |
|---|---|---|
| primeira jogada segura (o `mm_brs_fast`) | 90,3% | 3% |
| tabela dos hábitos (o `mm_brs_table`) | 90,3% | 6% |
| **rede** | **93,8%** | **45%** |

A primeira camada só soma as linhas das células acesas da janela, por isso cada previsão é barata; é pedida uma vez
por adversário vivo em cada nó dos adversários (não em cada folha).

**Verificação** (`tests/test_mm_brs_opp.py`): sem o modelo (`use=False`) a procura é exatamente a do `mm_brs_fast`;
a rede compilada dá o mesmo que a rede de NumPy que foi treinada; a jogada prevista é sempre livre.

**Fontes.** Schadd & Winands 2011 (BRS); Esser et al. (BRS+); Knegt, Drugan & Wiering 2018 (modelar os adversários
no Tron).
