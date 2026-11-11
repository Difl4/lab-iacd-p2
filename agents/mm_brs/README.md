
# mm_brs (Best-Reply Search)

Variante de pesquisa adversarial baseada em Schadd & Winands (2011) e Esser et al. (BRS+), construída sobre o `mm_ordering` e `mm_fill`.

**Conceito.** Em vez de expandir a combinação de jogadas de todos os adversários vivos (complexidade $3^k$), o `mm_brs` identifica a cada ronda o adversário vivo mais próximo (mais perigoso) e avalia apenas as 3 respostas desse adversário. Isto reduz dramaticamente o fator de ramificação e permite atingir profundidades superiores no tempo limite de 0,75 s.

**Componentes Herdadas:**

- **Endgame Fill (`mm_fill`):** Quando isolado, desativa a pesquisa e executa o preenchimento ideal.
- **Move Ordering (`mm_ordering`):** Reutiliza a tabela `best_moves` para tentar primeiro as melhores jogadas encontradas na profundidade anterior.
