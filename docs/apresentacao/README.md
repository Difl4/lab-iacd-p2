# Apresentação

A apresentação é uma única página HTML: desce-se secção a secção, e cada uma tem o nome de quem a apresenta
(Duarte 1–5, Manuel 6–7, Tiago 8–10, Beatriz 11–12). As animações são partidas reais do torneio de 5 de dezembro
(a 03, em que ficámos em 2.º, e a 05, em que ficámos em 15.º), com o que cada modelo calcula em cada turno.

## Como ver

O GitLab mostra o código do `index.html`, não a página. É preciso tê-lo no computador:

1. Fazer pull desta branch (ou descarregar o `index.html` pelo botão de download do GitLab).
2. Abrir `docs/apresentacao/index.html` no Chrome, Firefox ou Safari: duplo clique, ou
   - Linux: `xdg-open docs/apresentacao/index.html`
   - macOS: `open docs/apresentacao/index.html`
3. Pôr o browser em ecrã inteiro (F11; no macOS, ⌃⌘F). A página foi pensada para 1920×1080; se não couber,
   reduzir o zoom (Ctrl/⌘ e −).

O ficheiro já tem os dados todos dentro: não precisa de servidor, de Python nem de internet.

## Como navegar

- Roda do rato, ↓ ou PageDown para a secção seguinte; os números à esquerda saltam para cada secção.
- Em cada tabuleiro: ▶ anima a partida, ◀ e ▶| andam um turno, a barra escolhe o turno, as caixas ligam e
  desligam camadas, e o botão no canto alterna entre seguir a nossa mota e ver o tabuleiro inteiro.
- O botão "claro/escuro" no canto superior direito muda o tema.

## Como mudar

O texto e o estilo estão em `page.html`. O `index.html` é gerado a partir dele: não o editem à mão.

```bash
# depois de mudar page.html (1 s; usa os dados já calculados em dados.json.gz)
uv run python docs/apresentacao/build.py

# recalcular os dados a partir das transcrições do torneio (cerca de 5 min)
uv run python docs/apresentacao/build.py <caminho para transcripts.zip>
```

O `dados.json.gz` guarda o que foi calculado das partidas oficiais; só muda com o segundo comando.

As secções que explicam um agente (baselines, minimax, BRS, MCTS) usam partidas jogadas por esse agente, contra 15
agentes da equipa. O que o agente calcula é gravado no momento em que decide. Ficam em `jogos/`, e o `build.py`
junta-as à página. Para jogar uma de novo (o tempo depende de quanto o agente sobrevive):

```bash
uv run python docs/apresentacao/jogos.py iterative --seed 22   # voronoi, iterative, brs, acaso, mcts ou redes
```

Sementes usadas: voronoi 11, iterative 22, brs 21, acaso 15 (§8, MCTS com os adversários ao acaso), mcts 22 (§9, com a tabela) e redes 21 (§10, com as redes na raiz).

As secções 8–10 têm um botão "▶ uma iteração, passo a passo": três iterações reais da procura de cada secção, com
cada comparação, cada sorteio dos adversários, o território na folha e a atualização de cada nó. Estão em
`arvores.json.gz`, escrito por `arvores.py` (o mesmo ciclo do `nb_search_net`, com os mesmos números aleatórios;
`tests/test_apresentacao_arvores.py` confirma que a árvore é igual à da procura). Para as gerar de novo:

```bash
uv run python docs/apresentacao/arvores.py
uv run python docs/apresentacao/build.py
```
