# Os modelos da CNN da raiz

Os pesos de cada execução de `train.py` (PyTorch, `torch.load(..., map_location="cpu")`):

| ficheiro | execução |
|---|---|
| `run2.pt` | execução 2 (a referência dos `hardcases_run2.json`) |
| `run3.pt` | execução 3 |
| `run4_struct.pt` | execução 4: + portas e tampões como entradas (`hardcases_run4_struct.json`) |
| `run5_step16155.pt`, `run5_step29079.pt` | execução 5 (corte e corrida), dois pontos do treino (`*_run5_29079.*` nos resultados) |

Testados só offline (os scripts `*gate.py` e `hardcases.py` desta pasta); nenhum jogou partidas.
