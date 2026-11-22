"""MCTS_MERGE=K (pinned iterations): the search in K parts; after each part the trees are merged node by node (our
moves from the root) into one tree that every tree continues from, so later parts start from all trees' knowledge
(Tiago, 21 Nov: deeper trees than root parallelism; K = 1 is root parallelism, a merge per iteration one shared tree).
"""
import numpy as np

from agents.mcts import play as P
from agents.mcts.optimized import merge_scratch, nb_merge_forest
from tron.encoding import from_protocol
from tron.engine import TronGame


def _position(seed=71):
    game = TronGame(16, 128, seed=seed)
    for _ in range(30):
        game.step({r.index: "forward" for r in game.alive})
    return from_protocol(*game.observation(0))


def _paths(tree, t):
    """{path of our moves: (visits, value)} of tree t."""
    child, visits, value = tree[0][t], tree[1][t], tree[2][t]
    out, stack = {}, [(0, ())]
    while stack:
        node, path = stack.pop()
        out[path] = (int(visits[node]), float(value[node]))
        for a in range(3):
            if child[node, a] >= 0:
                stack.append((int(child[node, a]), path + (a,)))
    return out


def test_a_merge_sums_every_trees_gain_by_path_and_gives_all_trees_the_result():
    b, heads, heading, alive = _position()
    forest = P.new_forest(4, P.CAPACITY, 5)
    scratch = merge_scratch(P.CAPACITY)
    P._search(forest, b, heads, heading, alive, 50, P.net("MCTS_NET"))
    before = [_paths(forest, t) for t in range(4)]
    nb_merge_forest(forest, *scratch)
    after = [_paths(forest, t) for t in range(4)]
    assert all(a == after[0] for a in after)                      # one tree, copied to all
    union = set().union(*before)
    assert set(after[0]) == union
    for path in union:
        n = sum(t[path][0] for t in before if path in t)
        w = sum(t[path][1] for t in before if path in t)
        assert after[0][path][0] == n and np.isclose(after[0][path][1], w)


def test_the_second_merge_adds_only_what_each_tree_gained_since_the_first():
    b, heads, heading, alive = _position(72)
    forest = P.new_forest(4, P.CAPACITY, 6)
    scratch = merge_scratch(P.CAPACITY)
    with_net = P.net("MCTS_NET")
    for _ in range(2):
        P._search(forest, b, heads, heading, alive, 40, with_net)
        nb_merge_forest(forest, *scratch)
    assert int(forest[1][0, 0]) == 4 * 2 * 40                        # every iteration of every tree, once


def test_play_with_merges_gives_every_tree_the_whole_forests_iterations(monkeypatch):
    monkeypatch.setenv("MCTS_MERGE", "4")
    monkeypatch.setenv("MCTS_ITERATIONS", "200")
    monkeypatch.setenv("MCTS_THREADS", "3")
    game = TronGame(16, 128, seed=73)
    P.play(*game.observation(0))
    assert np.all(P._forest["trees"][1][:, 0] == 3 * 200)


def test_a_scaled_merge_gives_each_tree_its_share_and_still_counts_everything_once():
    b, heads, heading, alive = _position(74)
    forest = P.new_forest(4, P.CAPACITY, 7)
    scratch = merge_scratch(P.CAPACITY)
    with_net = P.net("MCTS_NET")
    for _ in range(2):
        P._search(forest, b, heads, heading, alive, 40, with_net)
        nb_merge_forest(forest, *scratch, True)
    assert int(scratch[1][0]) == 4 * 2 * 40                          # the merged tree: every iteration once
    assert np.all(forest[1][:, 0] == 2 * 40)                          # each tree: its share
    child, visits, value = forest[0][0], forest[1][0], forest[2][0]
    used = visits[:int(forest[3][0, 0])]
    assert used.min() >= 1                                            # no node left with 0 visits (PUCT divides)
    merged = _paths(forest, 0)
    assert all(np.isfinite(v) for _, v in merged.values())
