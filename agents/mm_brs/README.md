# mm_brs

O `mm_ordering`, mas no nó dos adversários apenas um deles joga de cada vez (Best-Reply Search): cada adversário vivo experimenta as suas 3 jogadas enquanto os restantes executam uma jogada segura imediata, e fica o pior resultado para nós. Em vez de expandir todas as combinações conjuntas ($3^k$), o fator de ramificação nos nós dos adversários desce para $3 \times k$, permitindo incluir todos os adversários vivos sem explodir o custo da pesquisa.

**O critério.** No nosso nó vai à frente a jogada de valor mais alto; no nó dos adversários percorrem-se todos os oponentes vivos (ordenados por proximidade na primeira ronda) e testam-se as 3 jogadas de cada um, mantendo os demais na sua primeira jogada segura (`first_safe_move`) para evitar mortes falsas por colisão frontal (BRS+). A tabela `best_moves` guarda o ramo *(adversário + jogada)* que provocou o corte ou o pior valor na profundidade anterior para o testar primeiro em *d* + 1. Isolado, enche como o `mm_fill`.

**Resultados.** Posições avaliadas e profundidade alcançada em 0,75 s (17 riders no 128²):

| rondas | `mm_ordering` (equipa de 2) | `mm_brs` (todos os vivos) |
| ------ | ----------------------------- | --------------------------- |
| 2      | 1 527                         | *(a preencher)*           |
| 3      | 9 821                         | *(a preencher)*           |

Profundidade completa em 0,75 s: *(a preencher após benchmark)*.

**Jogos.** Comparação em jogos emparelhados (17 riders no 128², 1 s por jogada):

- Contra o `mm_paranoid_all` (`data/games`, `tron.ranking add`): *(a preencher após correr o torneio)*.

**Fontes.** Schadd & Winands (2011), *Best-Reply Search*; Esser et al., *BRS+* (movimentos padrão seguros e ordenação); Nijssen & Winands, comparação empírica entre $\text{Max}^n$, *Paranoid* e BRS.

**Verificação.** `tests/test_mm_brs.py`: o nó dos adversários avalia os $3 \times k$ ramos individuais mantendo os restantes com `first_safe_move`; a política inclui todos os adversários vivos ordenados por proximidade; isolado, enche como o `mm_fill`.
