"""Every agent under agents/ honours the same contract, discovered folder by folder.

A new agent needs no test of its own to be held to: answering the exact play() protocol with a legal
move on the tournament board, under the time limit, with twins (standard.py / optimized.py) that agree,
and importing no other agent. Its own behaviour gets its own tests, in its folder's README or here.
"""

import ast
import importlib
import time
import unittest
from pathlib import Path

import numpy as np

from tron.agent import compiled_policy
from tron.engine import TronGame

AGENTS = Path(__file__).resolve().parents[1] / "agents"
NAMES = sorted(p.name for p in AGENTS.iterdir() if (p / "play.py").is_file())
BASELINES = ("safe_random", "greedy_space")
LIMIT_S = 1.0                      # the tournament's limit (spec §4); the margin is each agent's to keep


def boards(count, seed):
    """Positions from real games of the reference engine, early and late."""
    rng = np.random.default_rng(seed)
    out = []
    for g in range(count):
        game = TronGame(int(rng.integers(2, 7)), int(rng.choice([8, 12, 20])), seed=seed + g)
        for _ in range(int(rng.integers(0, 25))):
            if game.over:
                break
            game.step({r.index: ("forward", "left", "right")[int(rng.integers(0, 3))] for r in game.alive})
        if len(game.alive) >= 1 and not game.over:
            out.append(game)
    return out


class AgentContract(unittest.TestCase):

    def test_there_are_agents_to_check(self):
        self.assertTrue(set(BASELINES) <= set(NAMES), NAMES)

    def test_play_answers_legally_on_the_tournament_board_in_time(self):
        game = TronGame(n_riders=14, size=128, seed=0)
        for name in NAMES:
            with self.subTest(agent=name):
                play = importlib.import_module(f"agents.{name}.play").play
                worst = 0.0
                for index in (0, 5, 13):
                    board, position, opponents = game.observation(index)
                    start = time.perf_counter()
                    move = play(board, position, opponents)
                    worst = max(worst, time.perf_counter() - start)
                    self.assertIn(move, ("forward", "left", "right"))
                self.assertLess(worst, LIMIT_S)

    def test_twins_choose_the_same_move(self):
        positions = boards(150, seed=1)
        rng = np.random.default_rng(2)
        for name in NAMES:
            folder = AGENTS / name
            if not (folder / "standard.py").is_file():
                continue
            standard = importlib.import_module(f"agents.{name}.standard").policy
            optimized = compiled_policy(f"agents.{name}")
            if optimized is None:
                continue
            with self.subTest(agent=name):
                for game in positions:
                    from tron.encoding import from_game
                    board, heads, heading, alive, _ = from_game(game)
                    me = int(np.flatnonzero(alive)[0])
                    u = float(rng.random())
                    a = standard(board.copy(), heads.copy(), heading.copy(), alive.copy(), me, u)
                    b = optimized(board.copy(), heads.copy(), heading.copy(), alive.copy(), me, u)
                    self.assertEqual(int(a), int(b), f"turn {game.turn}, seed-board {board.shape}")

    def test_no_agent_imports_another(self):
        for name in NAMES:
            for path in (AGENTS / name).rglob("*.py"):
                tree = ast.parse(path.read_text())
                for node in ast.walk(tree):
                    mods = []
                    if isinstance(node, ast.Import):
                        mods = [a.name for a in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        mods = [node.module]
                    for mod in mods:
                        parts = mod.split(".")
                        with self.subTest(file=str(path.relative_to(AGENTS)), imports=mod):
                            self.assertFalse(parts[0] == "agents" and len(parts) > 1 and parts[1] != name,
                                             "shared code belongs in tron/, not in another agent")

    def test_standard_never_imports_its_twin(self):
        for name in NAMES:
            path = AGENTS / name / "standard.py"
            if path.is_file():
                with self.subTest(agent=name):
                    self.assertNotIn("optimized", path.read_text().split('"""')[-1])


class BaselinesNeverCrashWithASafeMove(unittest.TestCase):

    def test_baselines(self):
        from tron.encoding import DC, DR, TURN, from_game
        for name in BASELINES:
            policy = importlib.import_module(f"agents.{name}.standard").policy
            with self.subTest(agent=name):
                for game in boards(150, seed=3):
                    board, heads, heading, alive, _ = from_game(game)
                    me = int(np.flatnonzero(alive)[0])
                    n = board.shape[0]
                    safe = [m for m in range(3) if board[(heads[me, 0] + DR[(heading[me] + TURN[m]) % 4]) % n,
                                                         (heads[me, 1] + DC[(heading[me] + TURN[m]) % 4]) % n] == 0]
                    move = policy(board, heads, heading, alive, me, 0.37)
                    if safe:
                        self.assertIn(move, safe)


if __name__ == "__main__":
    unittest.main()
