"""docs/apresentacao/arvores.py: the iterations it writes down are the search's own (its tree is nb_search_net's)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "apresentacao"))
import arvores  # noqa: E402


def _position():
    from tron.encoding import from_protocol
    from tron.engine import TronGame
    game = TronGame(n_riders=6, size=128, max_turns=1000, seed=3)
    for _ in range(25):
        game.step({r.index: "forward" for r in game.alive})
    return from_protocol(*game.observation(0))


@pytest.mark.parametrize("kind", ["ucb", "tabela", "redes"])
def test_trace_builds_the_searchs_tree(kind):
    from agents.mcts.optimized import nb_search_net, new_tree
    b, hs, hd, al = _position()
    args, _ = arvores.setup(kind, b, hs, hd, al, 30)
    traced, events = arvores.run(kind, args, b, hs, hd, al, 7, 60, 4)
    real = new_tree(1 << 14, 7)
    if "root" in args:
        real[5][0] = args["root"]
    extra = {k: args[k] for k in ("straight", "prev", "fovea") if k in args}
    nb_search_net(real, b, hs, hd, al, 0, 64, args["weights"], args["crop"], args["puct"], 0, **extra)
    assert len(events) == 4 and all(ev[-1]["e"] == "backup" for ev in events)
    nodes = int(real[3][0])
    assert nodes > 10 and int(traced[3][0]) == nodes
    for x, y in zip(traced, real):
        np.testing.assert_array_equal(x[:nodes] if x.ndim else x, y[:nodes] if y.ndim else y)
