"""Throughput of the reference engine, the batched environment and every feature twin.

    python -m tron.bench            # prints a table; numbers depend on the machine

Run it after changing a kernel, and quote it (with the machine) when a speed claim goes in the report.
"""

import os
import time

import numpy as np

from agents.greedy_space import optimized as greedy_opt
from agents.greedy_space import standard as greedy_std
from agents.greedy_space.play import play as greedy_space
from agents.safe_random.play import play as safe_random
from tron.encoding import from_game
from tron.engine import TronGame, play_game
from tron.env import VecTron
from tron.optimized import features as of
from tron.standard import features as sf


def _rate(fn, seconds=2.0):
    fn()                                         # compile / warm up outside the clock
    count, start = 0, time.perf_counter()
    while time.perf_counter() - start < seconds:
        count += fn()
    return count / (time.perf_counter() - start)


def reference(riders, size):
    seed = iter(range(10**9))

    def one_game():
        return play_game([safe_random] * riders, size=size, seed=next(seed)).turn * riders
    return _rate(one_game)


def vectron(games, riders, size, obs):
    env = VecTron(games, riders, size=size, seed=0, learner=0, obs=obs)
    env.reset()
    zeros = np.zeros((games, riders), np.int8)

    def one_step():
        _, _, info = env.step(zeros)
        return int(env.alive.sum() + info["died"].sum())
    return _rate(one_step)


def twins(size=128, riders=14):
    game = TronGame(riders, size, seed=0)
    while game.turn < 150 and not game.over:
        game.step({r.index: greedy_space(*game.observation(r.index)) for r in game.alive})
    board, heads, heading, alive, _ = from_game(game)
    r, c = heads[0]
    cases = [("space", sf.space, of.nb_space, (board, r, c)),
             ("territory", sf.territory, of.nb_territory, (board, heads, alive)),
             ("window 31", sf.window, of.nb_window, (board, r, c, heading[0], 31)),
             ("move_features", sf.move_features, of.nb_move_features, (board, heads, heading, alive, 0)),
             ("greedy_space", greedy_std.policy, greedy_opt.nb_policy, (board, heads, heading, alive, 0, 0.5))]
    rows = []
    for name, std, opt, args in cases:
        t_std = 1 / _rate(lambda: (std(*args), 1)[1], 1.0)
        t_opt = 1 / _rate(lambda: (opt(*args), 1)[1], 1.0)
        rows.append((name, t_std * 1e3, t_opt * 1e3))
    return rows


def main():
    print(f"machine: {os.cpu_count()} logical CPUs; numbers are rider-moves per second unless noted\n")
    print(f"{'setup':<46}{'rider-moves/s':>16}")
    for riders, size in ((4, 32), (14, 128)):
        print(f"{f'reference engine, safe_random, {riders} riders {size}²':<46}{reference(riders, size):>16,.0f}")
    for games, riders, size in ((256, 4, 32), (64, 14, 128)):
        for obs in ((), ("window",), ("window", "moves")):
            label = f"VecTron {games}×{riders} riders {size}², obs={'+'.join(obs) or 'none'}"
            print(f"{label:<46}{vectron(games, riders, size, obs):>16,.0f}")
    print(f"\n{'twin (one call, 128², 14 riders, ~turn 150)':<46}{'standard ms':>14}{'optimized ms':>14}{'speedup':>9}")
    for name, s, o in twins():
        print(f"{name:<46}{s:>14.3f}{o:>14.4f}{s / o:>8.0f}×")


if __name__ == "__main__":
    main()
