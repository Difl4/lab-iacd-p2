"""What the tournament takes (project statement, sections 4 and 5): play.py at the repository root, called with
play(board, position, opponent_heads), and packages.txt with the extra Nix packages."""

import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBMITTED = "agents.mcts.play"          # the internal competition's winner (experiments/ranking)


def test_the_root_play_is_the_submitted_agent():
    import play
    assert play.play.__module__ == SUBMITTED


def test_the_root_play_answers_the_exact_call_in_time():
    import play
    from tron.engine import TronGame
    game = TronGame(n_riders=17, size=128, seed=3)
    board, position, opponents = game.observation(0)
    assert board.shape == (128, 128) and len(position) == 3 and len(opponents) == 16
    start = time.perf_counter()
    move = play.play(board, position, opponents)
    assert move in ("forward", "left", "right") and time.perf_counter() - start < 1.0


def test_packages_txt_names_nix_python_packages_and_numba():
    lines = [line.strip() for line in (ROOT / "packages.txt").read_text().splitlines() if line.strip()]
    assert lines and all(line.startswith("python313Packages.") for line in lines)
    assert "python313Packages.numba" in lines
