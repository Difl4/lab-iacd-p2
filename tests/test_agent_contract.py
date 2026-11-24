"""Every agent under agents/ honours the same contract, discovered folder by folder.

A new agent needs no test of its own to be held to: answering the exact play() protocol with a legal
move on the tournament board, under the time limit, with twins (standard.py / optimized.py) that agree,
and importing other agents only as libraries (agent_import_problems). Its own behaviour gets its own tests, in its
folder's README or here.
"""

import ast
import importlib
import time
import unittest
from pathlib import Path

import numpy as np

from tron.agent import compiled_policy
from tron.engine import MOVE_LIMIT_S, TronGame

AGENTS = Path(__file__).resolve().parents[1] / "agents"
NAMES = sorted(p.name for p in AGENTS.iterdir() if (p / "play.py").is_file())
BASELINES = ("safe_random", "greedy_space")
LIMIT_S = MOVE_LIMIT_S             # the tournament's limit (tron.engine); the margin is each agent's to keep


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


def _agent_imports(agents_dir, name):
    """(file, module) for every import of `agents.<other>...` in agents/<name>/."""
    out = []
    for path in (agents_dir / name).rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for mod in mods:
                parts = mod.split(".")
                if parts[0] == "agents" and len(parts) > 1 and parts[1] != name:
                    out.append((path, mod))
    return out


def agent_import_problems(agents_dir):
    """An agent may build on another (a variant reusing its search or policy) but not on its play() (the entry
    point keeps state and compiles at import), never in a cycle, and a readable standard.py never pulls in any
    agent's optimized.py. Returns (file, module, reason) for each import that breaks this."""
    names = sorted(p.name for p in agents_dir.iterdir() if (p / "play.py").is_file())
    problems, uses = [], {n: set() for n in names}
    for name in names:
        for path, mod in _agent_imports(agents_dir, name):
            parts = mod.split(".")
            uses[name].add(parts[1])
            if len(parts) > 2 and parts[2] == "play":
                problems.append((path, mod, "imports another agent's play(): build on its search or policy"))
            if path.name == "standard.py" and len(parts) > 2 and parts[2] == "optimized":
                problems.append((path, mod, "standard.py imports an optimized twin"))
    for name in names:                                     # a cycle: name reaches itself through other agents
        seen, todo = set(), list(uses[name])
        while todo:
            other = todo.pop()
            if other == name:
                problems.append((agents_dir / name, name, "agents import each other in a cycle"))
                break
            if other not in seen and other in uses:
                seen.add(other)
                todo.extend(uses[other])
    return problems


def _tree(root, files):
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


class AgentImports(unittest.TestCase):
    """The import rule itself, on small made-up trees, then on the real one."""

    def setUp(self):
        import tempfile
        self.root = Path(tempfile.mkdtemp())

    def test_a_variant_may_build_on_another_agents_search(self):
        _tree(self.root, {"base/play.py": "", "base/search.py": "",
                          "variant/play.py": "from agents.base.search import best\n",
                          "variant/standard.py": "from agents.base.standard import policy\n"})
        self.assertEqual(agent_import_problems(self.root), [])

    def test_building_on_another_agents_play_or_in_a_cycle_is_refused(self):
        _tree(self.root, {"a/play.py": "from agents.b.play import play\n", "b/play.py": "import agents.a.search\n",
                          "c/play.py": "", "c/standard.py": "from agents.a.optimized import nb_policy\n"})
        reasons = sorted(r for _, _, r in agent_import_problems(self.root))
        self.assertEqual(reasons, ["agents import each other in a cycle", "agents import each other in a cycle",
                                   "imports another agent's play(): build on its search or policy",
                                   "standard.py imports an optimized twin"])

    def test_the_real_agents_follow_it(self):
        self.assertGreater(len(NAMES), 3)
        self.assertEqual(agent_import_problems(AGENTS), [])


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
