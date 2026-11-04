"""`VecTron`: many Tron games stepped together, for training.

    env = VecTron(games=256, riders=6, size=32, seed=0, opponents="safe_random")
    obs = env.reset()
    obs, reward, info = env.step(actions)       # actions: (games, riders) ints, 0 forward 1 left 2 right

* **One policy can play every rider** (parameter sharing): `learner` marks the slots whose moves come
  from `actions`; the other slots play `opponents` — any agent with a compiled twin, named
  ("greedy_space", "agents.mine") or given as its `nb_policy` — inside the step, with no Python per move.
* **Observations** are the components asked for in `obs`: `"window"` (games, riders, 3, k, k) uint8 —
  trails, opponent heads, cells opponents can enter next, rotated so the rider faces up — and
  `"moves"` (games, riders, 3, 4) float32 — per move: crash, contested, space, territory. Always
  present: `"alive"` and `"learner"` (games, riders) bool. `"moves"` costs far more than `"window"`.
* **Rewards** are per (game, rider). `"rank"`: at the end of a game, every rider in it receives
  (count - rank) / (count - 1), 1 for the winner and 0 for the first out. `"survival"`: 1 / max_turns
  per turn survived, so a whole game sums to the share of turns survived.
* **Finished games restart** inside `step`. `info["done"]` marks the games that finished on this step,
  `info["ranks"]` their final ranks, `info["died"]` the riders that died on it; the observation
  returned for a finished game is already the new game's.
* **Starts** are the reference engine's: game seeds come from `seed`, and a game with seed s opens
  exactly like `tron.engine.TronGame(count, size, seed=s)`.
"""

import importlib.util

import numpy as np

from tron.agent import compiled_policy
from tron.engine import start_positions
from tron.encoding import heading_index
from tron.optimized import batch as B

OBSERVATIONS = ("window", "moves")
REWARDS = ("rank", "survival")


class VecTron:
    def __init__(self, games, riders, size=32, max_turns=2000, seed=None, opponents="safe_random",
                 learner="all", obs=("window",), window=31, reward="rank"):
        """`riders` is a count, or a (low, high) range sampled per game (slots above a game's count
        stay empty). `learner` is "all", or a number of slots per game taken by the learner (slots
        0..m-1; starts are shuffled, so slot order carries no position)."""
        unknown = set(obs) - set(OBSERVATIONS)
        if unknown:
            raise ValueError(f"unknown observations {sorted(unknown)}; choose from {OBSERVATIONS}")
        if reward not in REWARDS:
            raise ValueError(f"unknown reward {reward!r}; choose from {REWARDS}")
        self.riders_range = (riders, riders) if isinstance(riders, int) else tuple(riders)
        self.games, self.R, self.size, self.max_turns = games, self.riders_range[1], size, max_turns
        if not 2 <= self.riders_range[0] <= self.R <= size:
            raise ValueError(f"riders must be between 2 and the board size, got {riders}")
        self.obs_names, self.k, self.reward_kind = tuple(obs), window, reward
        self.opponent_policy = _compiled_opponent(opponents)
        self.n_learner = self.R if learner == "all" else int(learner)
        self.seeds = np.random.SeedSequence(seed)
        self.rng = np.random.default_rng(self.seeds.spawn(1)[0])   # opponents' random numbers

        G, R, n = games, self.R, size
        self.board = np.zeros((G, n, n), np.uint8)
        self.heads = np.zeros((G, R, 2), np.int32)
        self.heading = np.zeros((G, R), np.int8)
        self.alive = np.zeros((G, R), np.bool_)
        self.death = np.full((G, R), -1, np.int32)
        self.turn = np.zeros(G, np.int32)
        self.count = np.zeros(G, np.int32)
        self.done = np.zeros(G, np.bool_)
        self.opponent = np.zeros((G, R), np.bool_)
        self.game_seed = np.zeros(G, np.uint64)
        self._window = np.zeros((G, R, B.CHANNELS, window, window), np.uint8)
        self._moves = np.zeros((G, R, 3, 4), np.float32)

    # -- games -------------------------------------------------------------------------------------

    def _start(self, g):
        seed = int(self.seeds.spawn(1)[0].generate_state(1, np.uint64)[0])
        rng = np.random.default_rng(seed)
        lo, hi = self.riders_range
        count = lo if lo == hi else int(np.random.default_rng(seed ^ 0x5EED).integers(lo, hi + 1))
        self.board[g] = 0
        self.alive[g] = False
        self.death[g] = -1
        self.opponent[g] = False
        for i, (r, c, d) in enumerate(start_positions(count, self.size, rng)):
            self.heads[g, i] = (r, c)
            self.heading[g, i] = heading_index(d)
            self.alive[g, i] = True
            self.board[g, r, c] = 1
            self.opponent[g, i] = i >= self.n_learner
        self.turn[g], self.count[g], self.done[g], self.game_seed[g] = 0, count, False, seed

    def reset(self):
        for g in range(self.games):
            self._start(g)
        return self._observe()

    def _observe(self):
        out = {"alive": self.alive.copy(), "learner": self.alive & ~self.opponent}
        if "window" in self.obs_names:
            B.nb_batch_windows(self.board, self.heads, self.heading, self.alive, self.done, self._window)
            out["window"] = self._window.copy()
        if "moves" in self.obs_names:
            self._moves[:] = 0
            B.nb_batch_move_features(self.board, self.heads, self.heading, self.alive, self.done, self._moves)
            out["moves"] = self._moves.copy()
        return out

    def step(self, actions):
        moves = np.asarray(actions, dtype=np.int8).reshape(self.games, self.R).copy()
        u = self.rng.random((self.games, self.R))
        B.nb_batch_policy(self.opponent_policy, self.opponent, self.board, self.heads, self.heading, self.alive, self.done, u, moves)
        was_alive = self.alive.copy()
        B.nb_batch_step(self.board, self.heads, self.heading, self.alive, self.death, self.turn,
                        self.done, self.max_turns, moves)
        finished = self.done.copy()
        ranks = np.zeros((self.games, self.R), np.float64)
        B.nb_batch_ranks(self.alive, self.death, self.count, ranks)
        ranks[~finished] = 0
        if self.reward_kind == "rank":
            span = np.maximum(self.count - 1, 1)[:, None]
            slots = np.arange(self.R)[None, :] < self.count[:, None]
            reward = np.where(finished[:, None] & slots, (self.count[:, None] - ranks) / span, 0.0)
        else:
            reward = np.where(was_alive & self.alive, 1.0 / self.max_turns, 0.0)
        info = {"done": finished, "ranks": ranks, "died": was_alive & ~self.alive,
                "turns": np.where(finished, self.turn, 0), "seeds": self.game_seed.copy()}
        for g in np.flatnonzero(finished):
            self._start(g)
        return self._observe(), reward.astype(np.float32), info


def _compiled_opponent(opponents):
    """An agent's compiled policy from its name ("greedy_space" or "agents.greedy_space") or itself."""
    if callable(opponents):
        return opponents
    package = opponents if "." in opponents else f"agents.{opponents}"
    if importlib.util.find_spec(package) is None:
        raise ValueError(f"no agent {package!r}: opponents names a folder under agents/")
    policy = compiled_policy(package)
    if policy is None:
        raise ValueError(f"{package} has no compiled twin (optimized.py), so it cannot run inside the step")
    return policy
