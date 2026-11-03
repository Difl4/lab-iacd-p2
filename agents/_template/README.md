# Template — copy this folder to start an agent

    cp -r agents/_template agents/<nome>

**What a folder holds**

| file | required | what |
|---|---|---|
| `play.py` | yes | `play(board, position, opponent_heads)`; usually just `play = make_play(__package__)` |
| `standard.py` | for a per-move policy | `policy(...)` — readable, the reference |
| `optimized.py` | optional | `nb_policy(...)` — the Numba twin, same move as `policy` for the same input |
| `weights/` | learned models | `.npz` files, loaded at import, forward pass in NumPy |
| `train/` | learned models | training code; the only place torch/TF may be imported |
| `README.md` | yes | the idea, how it was evaluated, results |

**Rules (checked by the tests and by the import rules)**

- Use the shared code in `tron/` freely; never import another agent. Something worth sharing goes into
  `tron/` by merge request, where every agent benefits.
- `standard.py` never imports `optimized.py`.
- Everything heavy (imports, weights, compilation) happens at import, never inside `play()`.
- `tests/test_agent_contract.py` picks up every folder here on its own: legal answers to the exact
  protocol on a 128×128 board, under the time limit, and twins that agree on random boards.

**Compete**

    python -m tron.evaluate agents.<nome>.play:play agents.greedy_space.play:play agents.greedy_space.play:play --games 200

**Train against it:** a compiled agent can be a `VecTron` opponent:
`VecTron(..., opponents="agents.<nome>")`.
