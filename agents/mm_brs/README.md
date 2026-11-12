
# mm_brs (Best-Reply Search)

O BRS pesquisa todos os adversários vivos, ordenados por proximidade. No nó dos adversários, cada um experimenta individualmente as suas 3 jogadas enquanto os restantes executam um movimento seguro imediato (`first_safe_move`); escolhe-se o ramo de pior resultado para nós.

**Vantagens em relação ao `mm_paranoid_all`:**

- **Redução do Fator de Ramificação:** Para $k$ adversários vivos, em vez de $3^k$ combinações conjuntas, explora até $3 \times k$ respostas por nó MIN. Isto permite atingir profundidades maiores dentro do tempo limite de 0,75 s.
- **Evasão de Mortes Falsas:** Adversários não ativos no ramo usam `first_safe_move` em vez de avançarem cegamente contra paredes.
- **Herança:** Mantém a tabela `best_moves` para ordenação de jogadas e o *solver* de enchimento (`nb_fill_move`) quando fica em área isolada.
