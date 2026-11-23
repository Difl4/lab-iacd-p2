# Iteração de perito com a MLP em todos os nós (22 Nov)

**Pergunta.** O ciclo de treino a 128 (gerações 1–4, a net1) estagnou. Duas causas medidas depois: os alvos eram as
visitas de uma procura de 800 iterações (com os alvos de valor a MLP foveada passou de .397 para .557 nas posições
difíceis, `../2026-11-13-foveated-mlp`), e a rede só mudava o ponto de partida da procura, não os valores que ela
calcula. Um ciclo à volta da MLP só na raiz fica parado por construção: os valores de cada jogada vêm da sub-árvore
(net1 e território), por isso uma MLP melhor quase não muda os rótulos (re-rotular com 3 200 iterações mudou ~4% e não
mediu nada). Com a MLP **em todos os nós**, a rede molda toda a árvore: uma rede melhor faz um professor melhor, que
faz uma rede melhor.

**O ciclo** (`loop.py`, uma geração por chamada, cada passo retomável):

1. **partidas**: 16 lugares do agente da geração (`agent.py`: a abertura afiada na raiz e a MLP em todos os nós), um
   núcleo por partida, iterações fixas, espalhadas pelos PCs;
2. **rótulos** (`label.py`): posições dessas partidas procuradas pelo professor, a mesma procura com mais iterações;
3. **entradas**: `fovea.py`, o desenho u4 com deriva 10 (o da MLP submetida);
4. **treino**: `fovea_train.py` nas 340 partidas de base e nos rótulos de todas as gerações, alvos de valor τ 0,01,
   várias sementes na GPU;
5. **escolha**: a semente com melhor metade A do conjunto de referência;
6. **portão**: partidas emparelhadas, a candidata (`play`) contra a atual (`play_b`), 8 lugares cada;
7. **decisão, fixada antes**: promove se a média de lugares ganhos for > 0; só é candidata ao torneio se o limite
   inferior do intervalo de 95% também for > 0, e então só depois de partidas com 8 trabalhadores numa árvore.

As GPUs servem o treino (minutos por semente); o resto é procura compilada em CPU, e é isso que marca o ritmo.

```bash
python loop.py                 # a próxima geração (~/lab-iacd-data/nodeloop: loop.json, state.json, loop.log)
python loop.py --status
touch ~/lab-iacd-data/nodeloop/HALT      # parar entre passos
```

**Só corre a sério** se a MLP em todos os nós não perder contra o agente submetido nas partidas com 8 trabalhadores
(`../2026-11-20-root-prior`, `play_s15_05_node_shared`, a decorrer).

## Ajudar com partidas (qualquer computador)

As partidas do ciclo são trabalhos numa fila (`jobs.py`, um servidor ao lado do ciclo, no desktop do Tiago): cada
computador que ajuda corre `worker.py`, que pede a próxima partida, joga-a e devolve o ficheiro, verificado (semente e
lugares) e guardado onde o ciclo o lê. As iterações de cada jogada são fixas, por isso um computador mais lento joga a
mesma partida, só demora mais. Uma partida usa um núcleo; `--par` escolhe quantas ao mesmo tempo.

1. **Rede:** aceitar o convite do Tiago para a máquina partilhada no Tailscale (instalar o Tailscale, entrar com a
   própria conta). O endereço e o token chegam por mensagem; o token não vai para o repositório.
2. **Código:** neste repositório, o ramo do ciclo, sem alterações locais em `tron/`, `agents/` nem nesta pasta: o
   servidor recusa um código diferente do do ciclo (mensagem 409; atualizar o ramo e voltar a começar).
3. **Correr**, da raiz do repositório, com o ambiente do projeto (NumPy e Numba chegam; sem GPU):

```bash
git fetch && git checkout node-mlp-loop && git pull
LOOP_TOKEN=<token> python experiments/2026-11-22-node-mlp-loop/worker.py --server http://<endereço>:8780 --name <nome> --par 4
```

Num MacBook, `--par` igual ao número de núcleos de desempenho deixa o computador utilizável. Parar com Ctrl-C: as
partidas a meio voltam para a fila quando o prazo delas acaba (8 h) e outro computador joga-as. O ficheiro da MLP de
cada partida é descarregado uma vez para `~/.cache/tron-loop`.

```bash
LOOP_TOKEN=<token> python experiments/2026-11-22-node-mlp-loop/jobs.py status --server http://<endereço>:8780
```

mostra as partidas à espera, quem joga o quê e quantas cada um já devolveu.
