# mm_brs_chambers

O [`mm_brs_fast`](../mm_brs_fast) com outra avaliação nas folhas: em vez do território (células a que chegamos
primeiro), a **árvore de câmaras com battlefront**. A procura não muda. O primeiro esboço da função e do agente é da
Beatriz Oliveira.

**Porquê.** 60–68% dos nossos minimax fecham-se sozinhos numa região pequena (`experiments/2026-11-23-mm-deaths`). O
território soma todas as células, mesmo as de dois quartos de que só se pode escolher um.

**Como se avalia um rider:**

1. O território dele parte-se em câmaras nos pontos de corte (células que, tapadas, o dividem em dois). De uma câmara
   para a seguinte não há regresso.
2. Uma câmara está no **battlefront** quando toca numa célula livre que não é dele ou na cabeça de outro rider.
3. O valor de uma câmara é o maior de:
   - **ficar:** as suas células, no máximo as que um caminho pode pisar num tabuleiro de xadrez;
   - **seguir para uma filha fora do battlefront:** as suas células + o valor da filha (há tempo para encher as duas);
   - **seguir para uma filha no battlefront:** só os passos até à entrada + o valor da filha (se enchermos esta
     primeiro, o adversário fica com a outra).

O valor da folha é o nosso menos a soma dos adversários, como no `mm_brs_fast`.

**Exemplo.** Estamos num quarto de 20 células, a um passo da porta de uma sala partilhada onde nos cabem 100. O
território dá 120; as câmaras dão 101, porque ou enchemos o quarto ou ficamos com a sala.

**Diferença da fonte.** O a1k0n só usa "ficar" em câmaras sem filhas. Com isso, uma sala de 1 000 células com uma
ponta de 3 no battlefront valeria pouco mais do que a ponta. Aqui "ficar" conta sempre.

**Código.** `tron/standard/chambers.py` (referência legível) e `tron/optimized/chambers.py` (o gémeo em Numba, que
calcula os valores na própria travessia de Tarjan, sem construir o grafo).

**Verificação** (`tests/test_chambers.py`): valores exatos em tabuleiros desenhados à mão; os gémeos iguais em 400
tabuleiros ao acaso e em 128²; nunca acima do território; sozinho, igual à árvore de quartos do `tron/standard/fill.py`.

**Velocidade** (30 posições 128², 8 riders no início): com o portátil parado, 319–376 µs por folha
contra 80–84 µs do território (~4×; o esboço custava ~8×). Em 0,75 s chega em média a 2,00 rondas, contra 2,63 do
`mm_brs_fast`.

**Resultados:** [`experiments/2026-12-02-mm-chambers`](../../experiments/2026-12-02-mm-chambers).

**Fontes.** a1k0n, "Google AI Challenge post-mortem" (2010), secção "applied graph theory"
(<https://www.a1k0n.net/2010/03/04/google-ai-postmortem.html>) e `max_articulated_space` em `MyTronBot.cc`; a ideia da
árvore de câmaras é do iouri, no fórum do concurso. Componentes biconexas: Tarjan, como em `tron/standard/fill.py`.
