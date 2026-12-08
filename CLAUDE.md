# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Project 2 of Laboratório de IA e Ciência de Dados (2026/27): an autonomous agent for multiplayer Tron light-cycles
(spec: `project2.pdf`). 128×128 toroidal board, simultaneous `forward`/`left`/`right` moves, 1.5 s per move in the
tournament (1 s in the spec, raised by the staff on 23 Nov: `MOVE_LIMIT_S` in `tron/engine.py`; overrun, exception
or illegal move ⇒ `forward`), up to 2000 turns, ranking by survival with ties averaged. Python 3.13 is the
tournament's version.

The team works on GitLab (`gitlab.up.pt/the-gummy-bears/lab-iacd-p2`): feature branch → merge request into `main`.
Prose (READMEs, experiment reports, the experiments table) is in European Portuguese; code, docstrings and commit
messages are in English, commit subjects shaped `Area: what changed` (e.g. `MCTS: ...`, `Experiment: ...`,
`Archive: ...`).

## Commands

```bash
conda activate tron                     # env from environment.yml (numpy, numba, pygame)
python -m pytest                        # all tests (pytest is not in environment.yml: pip install pytest)
python -m pytest tests/test_engine.py   # one file
python -m pytest tests/test_twins.py -k test_name   # one test
python -m tron.release agents.mcts.sharp:play <python with numba 0.61.0> <0.63.1> <0.67.0>   # rebuild submission/
python -m tron.gui human play           # play against the submitted agent (root play.py)
python -m tron.gui human agents.<name>.play
python -m tron.evaluate agents.<a>.play:play agents.greedy_space.play:play agents.greedy_space.play:play --games 200
python -m tron.bench                    # kernel speed on this machine
python experiments/build_pages.py       # experiments' README pages + experiments/index.html (needs pandoc)
```

There is no CI (no `.gitlab-ci.yml`, no runners): tests run only locally, so run them before opening a merge request.

About half the test files are plain pytest functions (`monkeypatch`, `tmp_path`), not `unittest.TestCase`:
`python -m unittest` silently skips them (e.g. `tests/test_release.py`, `tests/test_fill.py`, the `test_mcts_*` files).

`tron.evaluate` reports mean rank with a 95% CI; experiments compare agents by that interval (a variant counts as
better only when the CI excludes 0).

## Architecture

**Reference engine vs. fast kernels.** `tron/engine.py` (`TronGame`, `ask_agent`) is the rules as the tournament
runs them, and the ground truth. Everything search/training uses is reimplemented on arrays twice, identical by
construction:
- `tron/standard/` — readable Python/NumPy reference (`space`, `step`, ...).
- `tron/optimized/` — the same functions compiled with Numba, prefixed `nb_` with the same signature and result.

New functions go into `standard/` first, then get an `nb_` twin. Tests are not duplicated: `tests/test_twins.py`
runs every test against both via its `IMPLS` dict, and against `engine.py` game by game. Encoding is fixed in
`tron/encoding.py`: directions 0 N, 1 E, 2 S, 3 W; moves 0 forward, 1 left, 2 right; board uint8 (0 free, 1 trail).

**Numba is imported only in `tron/optimized/_jit.py`.** Compiled code is cached in `.numba_cache/<hash>/`, where the
hash covers every `.py` under `tron/`, `agents/` and `experiments/`, so any edit there triggers a recompile
(`TRON_NUMBA_CACHE=0` compiles in memory only). The released copy's `_jit` hashes only `submission/` and loads its
own `submission/shipped_cache/`.

**Agents: one folder per agent in `agents/`** (start from `agents/_template`). Contract, enforced by
`tests/test_agent_contract.py`, which discovers every folder and checks legal moves on 128×128, time < 0.9 s and that
both twins pick the same move:
- `standard.py` → `policy(board, heads, heading, alive, me, u)`; `optimized.py` → `nb_policy(...)` (optional twin);
  `play.py` → usually `play = make_play(__package__)` (`tron/agent.py` picks the Numba twin when available).
  Agents with their own state (MCTS, minimax with tables) write their own `play()`.
- An agent may build on another agent's modules (e.g. `from agents.mm_alphabeta.search import ...`) but never
  imports another agent's `play.py` (it holds state and compiles at import), and agents never import in a cycle.
- `standard.py` never imports any `optimized.py`.
- All heavy work (imports, weights, compilation) happens at import time, never inside `play()`.
- torch/TF are imported only under an agent's `train/`; inference is a NumPy forward over `weights/*.npz`.
- Shared code goes into `tron/` through a merge request, not into an agent folder.

**The submission is a sealed release in `submission/`, not the development tree.** Root `play.py` imports only
`submission.play`. `python -m tron.release <module:function> [python ...]` plays the agent to trace the modules and
files it uses, copies them into `submission/` with imports rewritten to `submission.*`, builds `shipped_cache/` for
each Numba version the tournament's Nix may install, and refuses to finish unless the copy plays exactly as its
source. `submission/RELEASE.json` records the agent, the commit and each file's hash. Never edit `submission/` by hand;
a merge into `tron/`, `agents/` or `experiments/` changes nothing in the tournament until the next release. Why: a cold
compile takes ~77 s against the tournament's 30 s start-up wait, and a merge on 24 Nov without a rebuilt cache kept us
out of every game on 25 Nov.

The released agent is `agents.mcts.sharp` (the internal winner since 22 Nov): `agents.mcts.play` with `net1` on one tree
shared by all cores, root priors blended with the foveated MLP's (`agents/mcts/fovea_root.py`) and sharpened in the
opening, the MLP at every node below the root since 23 Nov (`experiments/2026-11-20-root-prior`). `sharp_exploit`
(opponent prediction from team clones) was released on 1 Dec and reverted on 2 Dec after tournament timeouts.
`tests/test_submission.py` (`SUBMITTED`) checks that root `play.py` loads only `submission/`, that it is unedited since
the release, that a fresh import compiles nothing, the exact call and timing, and `packages.txt`.

**MCTS (`agents/mcts/`).** Open-loop tree over our own moves only; simulated opponents move by a net, a table of
the other teams' habits, or a safe random move; leaves are scored by territory (or `MCTS_LEAF=life`); 8 trees, one
per core, within a self-adapting ~1 s budget; when isolated, the endgame fill solver (`tron/*/fill.py`) takes over.
Every option is an environment variable `MCTS_*` read in `agents/mcts/play.py` (`MCTS_NET`, `MCTS_LEAF`,
`MCTS_HOSTILE`, `MCTS_ROLLOUT`, `MCTS_LADDER`, `MCTS_BUDGET_S`, ...). New options are off by default and must
leave the search exactly as before when off (no extra random draws). A `_B` suffix (`MCTS_LEAF_B`, ...) configures
`play_b`, so two variants can play in the same game. The net is trained by Expert Iteration in `agents/mcts/train/`
(`generate.py` self-play → `train.py` → `loop.py` gate). Full design in `agents/mcts/README.md`.

The minimax family (`mm_*`) are variants built on each other (paranoid, alpha-beta, BRS, max-n, opponent table,
...). Each folder's README states what it changes.

**Simulation for training.** `tron/env.py` `VecTron` is a vectorised environment over many games, using
`tron/optimized/batch.py` on all cores. Non-learner seats play any agent with an `optimized.py`
(`opponents="agents.<name>"`).

**Game archive (`data/`).** `data/games/index.jsonl` has one line per game, plus `data/games/<source>/<id>.npz` for
the moves. The id is a hash of the game itself, so re-importing is idempotent. Query with
`tron.archive.query(...)` / `archive.load(id)`, add games with `data/import_games.py`
(`training` | `paired` | `transcripts`). Experiment nets live in `data/nets/` (use via
`MCTS_NET=data/nets/<name>.npz`); the submitted ones are in `agents/mcts/weights/`.

**Experiments (`experiments/<date>-<name>/`).** Each folder holds the question and numbers in `README.md`, the
scripts as they ran (typically `run.py` for the parallel game queue, `game.py` for one game in a subprocess and
`report.py` for the tables), small or compressed results in `results/`, and often a `report.html` built with
`experiments/gameview.py`. `build_pages.py` never overwrites a folder's own `report.html`, but it does regenerate
other folders' pages whose README changed: commit only the pages of the experiments your merge request touches.
`touch results/STOP` stops a running `run.py` from starting new games. When an
experiment is added or its status changes, update the table in `experiments/README.md`. Long arenas must run
with the machine on AC power, since sleeping kills games.
