"""The MCTS training data: what each sample says must match the game it came from."""

import numpy as np

from agents.mcts.train.generate import play_game
from tron.engine import TronGame
from tron.encoding import DC, DR, from_game
from tron.optimized.batch import TRAILS
from tron.optimized.rules import nb_ranks

GAME = dict(seed=5, riders=4, size=32, iterations=30, window=15)


def test_root_visits_count_every_iteration():
    d = play_game(**GAME)
    assert len(d["visits"]) > 0
    np.testing.assert_array_equal(d["visits"].sum(axis=1), GAME["iterations"])


def test_value_is_the_riders_final_normalised_rank():
    d = play_game(**GAME)
    ranks = d["final_ranks"]
    n = GAME["riders"]
    np.testing.assert_allclose(d["value"], (n - ranks[d["rider"]]) / (n - 1))
    assert set(np.unique(d["rider"])) <= set(range(n))


def test_final_ranks_are_the_games_own():
    """Replaying the recorded moves of every rider on the reference engine ends with the same ranks."""
    d = play_game(**GAME)
    game = TronGame(n_riders=GAME["riders"], size=GAME["size"], seed=GAME["seed"])
    names = ["forward", "left", "right"]
    for turn_moves in d["moves"]:
        if game.over:
            break
        game.step({r.index: names[turn_moves[r.index]] for r in game.alive})
    assert game.over
    _, _, _, alive, death = from_game(game)
    np.testing.assert_allclose(nb_ranks(alive, death), d["final_ranks"])


def test_window_is_centred_on_the_rider_facing_up():
    d = play_game(**GAME)
    half = GAME["window"] // 2
    assert (d["window"][:, TRAILS, half, half] == 1).all()                 # its own head
    # row half - 1 is the cell straight ahead: checked on the opening position
    game = TronGame(n_riders=GAME["riders"], size=GAME["size"], seed=GAME["seed"])
    board, heads, heading, _, _ = from_game(game)
    first = np.flatnonzero(d["turn"] == 0)
    assert len(first) == GAME["riders"]
    for k in first:
        i = d["rider"][k]
        r, c = (heads[i, 0] + DR[heading[i]]) % GAME["size"], (heads[i, 1] + DC[heading[i]]) % GAME["size"]
        assert d["window"][k, TRAILS, half - 1, half] == board[r, c]


def test_the_same_seed_gives_the_same_data():
    a, b = play_game(**GAME), play_game(**GAME)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


def test_isolated_moves_are_not_samples():
    """The fill plays them; the network is never asked about them."""
    d = play_game(**GAME)
    assert not d["isolated"][d["turn"], d["rider"]].any()
    assert d["isolated"].any()          # the population the rule governs is not empty


def _net_file(tmp_path, move, k=7):
    """A net that ignores its input and always prefers `move`, saved as export writes it."""
    from agents.mcts.standard import NET_ARRAYS
    shapes = [(3 * k * k + 1, 4), (4,), (4, 4), (4,), (4, 3), (3,), (4, 1), (1,)]
    arrays = [np.zeros(s, np.float32) for s in shapes]
    arrays[5] = np.full(3, -8.0, np.float32)
    arrays[5][move] = 8.0
    path = tmp_path / f"prefers_{move}.npz"
    np.savez(path, crop=k, **dict(zip(NET_ARRAYS, arrays)))
    return path


def test_a_game_with_a_net_searches_where_the_net_points(tmp_path):
    d = play_game(**GAME, net=str(_net_file(tmp_path, 2)), puct=1.0)
    assert (d["visits"].argmax(axis=1) == 2).mean() > 0.8      # right, except where right is a wall


def test_a_net_at_puct_zero_plays_the_plain_game(tmp_path):
    plain = play_game(**GAME)
    zero = play_game(**GAME, net=str(_net_file(tmp_path, 2)), puct=0.0)
    for key in set(plain) - {"net"}:                           # the record says which net was loaded
        np.testing.assert_array_equal(plain[key], zero[key])


def test_every_game_records_who_played_it(tmp_path):
    path = str(_net_file(tmp_path, 1))
    assert str(play_game(**GAME)["net"]) == "" and float(play_game(**GAME)["puct"]) == 0.0
    d = play_game(**GAME, net=path, puct=0.7)
    assert str(d["net"]) == path and float(d["puct"]) == 0.7


def test_a_game_records_its_opponent_model(tmp_path):
    path = str(_net_file(tmp_path, 1))
    assert int(play_game(**GAME, net=path)["opponents"]) == 0
    assert int(play_game(**GAME, net=path, opponents=5)["opponents"]) == 5


def test_workers_do_not_deadlock_after_torch_ran_in_the_parent(tmp_path):
    """The loop trains with torch, then generates in the same process. With Numba on its OpenMP layer, a
    worker forked from a process whose OpenMP threads exist hangs at its first parallel call (0% CPU)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    import pytest
    pytest.importorskip("torch")
    script = (
        "import torch\n"
        "x = torch.randn(4_000_000); (x * x + x).sum()          # torch's OpenMP threads start here\n"
        "from agents.mcts.train.generate import generate\n"
        f"generate([1, 2], {str(tmp_path)!r}, 2, riders=3, size=16, iterations=20)\n"
    )
    repo = Path(__file__).resolve().parents[1]
    env = {**os.environ, "NUMBA_THREADING_LAYER": "omp", "PYTHONPATH": str(repo), "CUDA_VISIBLE_DEVICES": ""}
    try:
        subprocess.run([sys.executable, "-c", script], env=env, cwd=repo, timeout=120, check=True,
                       capture_output=True)
    except subprocess.TimeoutExpired:
        pytest.fail("generate hung after torch ran in the parent")
    assert sorted(p.name for p in tmp_path.glob("seed_*.npz")) == ["seed_000001.npz", "seed_000002.npz"]


def test_each_rider_searches_with_its_own_budget():
    d = play_game(**{**GAME, "budgets": (10, 200)})
    budgets = d["budgets"]
    assert budgets.shape == (GAME["riders"],) and len(set(budgets.tolist())) > 1
    assert ((budgets >= 10) & (budgets <= 200)).all()
    np.testing.assert_array_equal(d["iterations"], budgets[d["rider"]])
    np.testing.assert_array_equal(d["visits"].sum(axis=1), d["iterations"])   # each sample says its budget


def test_the_budgets_are_fixed_by_the_seed():
    from agents.mcts.train.generate import rider_budgets
    np.testing.assert_array_equal(rider_budgets(7, 17, 800, (50, 1600)), rider_budgets(7, 17, 800, (50, 1600)))
    assert not np.array_equal(rider_budgets(7, 17, 800, (50, 1600)), rider_budgets(8, 17, 800, (50, 1600)))
    np.testing.assert_array_equal(rider_budgets(7, 17, 800), np.full(17, 800))


def test_without_budgets_every_sample_records_the_fixed_iterations():
    d = play_game(**GAME)
    np.testing.assert_array_equal(d["iterations"], GAME["iterations"])


def test_only_the_weak_riders_take_the_budgets():
    from agents.mcts.train.generate import rider_budgets
    b = rider_budgets(3, 17, 800, (25, 400), weak=8)
    assert (b == 800).sum() == 9
    assert ((b[b != 800] >= 25) & (b[b != 800] <= 400)).all()
    assert not np.array_equal(np.flatnonzero(b != 800), np.flatnonzero(rider_budgets(4, 17, 800, (25, 400), 8) != 800))


# --- playout caps: full searches on a share of the moves become the policy examples ----------------------------

CAPS = dict(full=0.4, fast=10, opening=60, later=30)
PHASES = dict(seed=5, riders=8, size=32, iterations=30, window=15)      # with CAPS, 37 full later-phase moves
SPLIT = dict(PHASES, seed=3)                                             # with full=(1, 0), 38 later-phase moves


def test_with_caps_each_strong_move_is_full_or_fast_and_says_which():
    from agents.mcts.train.generate import FAST, FULL
    d = play_game(**PHASES, caps=CAPS)
    kind, it, alive = d["kind"], d["iterations"], d["alive_count"]
    assert set(np.unique(kind)) <= {FAST, FULL}
    np.testing.assert_array_equal(it[kind == FAST], CAPS["fast"])
    opening = alive >= PHASES["riders"] - 2
    assert ((kind == FULL) & opening).any() and ((kind == FULL) & ~opening).any()   # both phases are checked
    np.testing.assert_array_equal(it[(kind == FULL) & opening], CAPS["opening"])
    np.testing.assert_array_equal(it[(kind == FULL) & ~opening], CAPS["later"])
    np.testing.assert_array_equal(d["visits"].sum(axis=1), it)                  # every search ran its budget
    share = (kind == FULL).mean()
    assert 0.25 < share < 0.55, share                                           # about `full` of the moves


def test_without_caps_the_games_are_as_before_and_every_strong_move_is_full():
    from agents.mcts.train.generate import FULL
    d = play_game(**GAME)
    assert (d["kind"] == FULL).all() and (d["iterations"] == GAME["iterations"]).all()


def test_weak_riders_keep_their_budget_and_are_marked_weak():
    from agents.mcts.train.generate import FAST, FULL, WEAK
    d = play_game(**GAME, budgets=(5, 20), weak=2, caps=CAPS)
    weak = np.isin(d["rider"], np.flatnonzero(d["budgets"] != GAME["iterations"]))
    assert (d["kind"][weak] == WEAK).all() and set(np.unique(d["kind"][~weak])) <= {FAST, FULL}
    np.testing.assert_array_equal(d["iterations"][weak], d["budgets"][d["rider"][weak]])


def test_the_same_seed_draws_the_same_caps():
    a, b = play_game(**GAME, caps=CAPS), play_game(**GAME, caps=CAPS)
    np.testing.assert_array_equal(a["kind"], b["kind"])
    np.testing.assert_array_equal(a["moves"], b["moves"])


def test_the_share_of_full_searches_can_differ_between_opening_and_later():
    from agents.mcts.train.generate import FAST, FULL
    d = play_game(**SPLIT, caps={**CAPS, "full": (1.0, 0.0)})
    opening = d["alive_count"] >= SPLIT["riders"] - 2
    assert opening.any() and (~opening).any()
    assert (d["kind"][opening] == FULL).all() and (d["kind"][~opening] == FAST).all()


def test_a_full_move_can_be_several_trees_whose_visits_add_up():
    """caps["trees"] = k: a full search is k trees of budget / k each (votes combined, as the tournament's root
    parallelism); fast moves stay one tree."""
    from agents.mcts.train.generate import FAST, FULL
    caps = {**CAPS, "trees": 4, "opening": 60, "later": 32}
    d = play_game(**PHASES, caps=caps)
    full = d["kind"] == FULL
    assert full.any()
    np.testing.assert_array_equal(d["visits"][full].sum(axis=1), d["iterations"][full])
    np.testing.assert_array_equal(d["visits"][d["kind"] == FAST].sum(axis=1), CAPS["fast"])
    assert (d["visits"][full].max(axis=1) > 0).all()
    a, b = play_game(**PHASES, caps=caps), play_game(**PHASES, caps=caps)
    np.testing.assert_array_equal(a["moves"], b["moves"])
    one = play_game(**PHASES, caps={**caps, "trees": 1})
    n = min(len(one["moves"]), len(a["moves"]))
    assert len(one["moves"]) != len(a["moves"]) or (one["moves"][:n] != a["moves"][:n]).any()   # trees change play


def _table_file(tmp_path, p, name="table.json"):
    from agents.mcts.train.table import write
    path = tmp_path / name
    write(np.full((2, 2, 5), p), path)
    return str(path)


def test_with_a_table_the_search_is_given_every_riders_real_previous_move(tmp_path, monkeypatch):
    from agents.mcts.train import generate as G
    seen = []
    real = G.nb_search_net

    def spy(tree, board, heads, heading, alive, i, iterations, weights, crop, puct, opponents, value_net, table, prev):
        seen.append((int(board.sum()), prev.copy(), table.copy()))
        return real(tree, board, heads, heading, alive, i, iterations, weights, crop, puct, opponents, value_net, table, prev)

    monkeypatch.setattr(G, "nb_search_net", spy)
    d = G.play_game(**GAME, net=str(_net_file(tmp_path, 1)), straight=_table_file(tmp_path, 0.9))
    assert str(d["straight_kind"]) == "table" and int(d["seed"]) == GAME["seed"]
    assert all((table == 0.9).all() for _, _, table in seen)
    turns = sorted({cells for cells, _, _ in seen})                 # the board fills by one cell per living rider
    by_turn = {cells: prev for cells, prev, _ in seen}
    assert not by_turn[turns[0]].any()                              # before the first move: nothing known, straight
    turned = 0
    for t in range(1, min(len(turns), len(d["moves"]))):
        np.testing.assert_array_equal(by_turn[turns[t]], d["moves"][t - 1] != 0)
        turned += int((d["moves"][t - 1] != 0).sum())
    assert turned > 0                                               # the rule was checked on real turns


def test_a_table_changes_the_games_and_no_table_leaves_them_as_before(tmp_path):
    net = str(_net_file(tmp_path, 0))
    plain = play_game(**GAME, net=net)
    assert str(plain["straight"]) == "" and str(plain["straight_kind"]) == ""
    straight = play_game(**GAME, net=net, straight=_table_file(tmp_path, 0.99))
    assert not np.array_equal(plain["q"], straight["q"])            # the simulated riders moved differently


def test_the_wall_blind_share_of_the_games_is_drawn_by_the_seed(tmp_path):
    net, table = str(_net_file(tmp_path, 0)), _table_file(tmp_path, 0.5)
    kinds = [str(play_game(seed=s, riders=3, size=16, iterations=8, window=7, net=net, straight=table,
                           wall_blind_share=0.5)["straight_kind"]) for s in range(8)]
    assert set(kinds) == {"table", "wall_blind"}
    again = str(play_game(seed=3, riders=3, size=16, iterations=8, window=7, net=net, straight=table,
                          wall_blind_share=0.5)["straight_kind"])
    assert again == kinds[3]


def test_a_table_without_a_net_is_refused(tmp_path):
    import pytest
    with pytest.raises(ValueError, match="needs --net"):
        play_game(**GAME, straight=_table_file(tmp_path, 0.5))


def _ladder_file(tmp_path, straight=0.5, name="ladder.npz"):
    from agents.mcts.standard import LADDER_SHAPE
    table = np.zeros(LADDER_SHAPE)
    table[..., 0] = straight
    table[..., 1:] = (1 - straight) / 2
    path = tmp_path / name
    np.savez_compressed(path, table=table)
    return str(path)


def test_with_a_history_table_the_search_is_given_every_riders_real_history(tmp_path, monkeypatch):
    from agents.mcts.standard import history_step, new_history
    from agents.mcts.train import generate as G
    seen = []
    real = G.nb_search_net

    def spy(tree, board, heads, heading, alive, i, iterations, weights, crop, puct, opponents, value_net, table, prev,
            ladder, hist):
        assert table is None and prev is None and ladder is not None
        seen.append((int(board.sum()), hist.copy(), alive.copy()))
        return real(tree, board, heads, heading, alive, i, iterations, weights, crop, puct, opponents, value_net,
                    table, prev, ladder, hist)

    monkeypatch.setattr(G, "nb_search_net", spy)
    neutral = _net_file(tmp_path, 0)
    with np.load(neutral) as z:
        arrays = dict(z)
    arrays["bp"] = np.zeros(3, np.float32)                          # no move preferred: the search decides
    np.savez(neutral, **arrays)
    d = G.play_game(**dict(GAME, size=24), net=str(neutral), ladder=_ladder_file(tmp_path))
    assert str(d["ladder"]).endswith("ladder.npz") and str(d["ladder_kind"]) == "table" and str(d["straight"]) == ""
    by_turn = {cells: (hist, alive) for cells, hist, alive in seen}
    turns = sorted(by_turn)
    truth = new_history(GAME["riders"])
    checked, turned = 0, 0
    for t in range(min(len(turns), len(d["moves"]))):
        hist, alive = by_turn[turns[t]]
        np.testing.assert_array_equal(hist[alive], truth[alive])
        for i in np.flatnonzero(alive):
            history_step(truth, i, int(d["moves"][t, i]))
            turned += int(d["moves"][t, i] != 0)
        checked += 1
    assert checked >= 5 and turned >= 3                             # riders did turn: the sides were followed


def test_a_history_table_changes_the_games_and_cannot_be_used_with_a_straight_table_or_without_a_net(tmp_path):
    import pytest
    net = str(_net_file(tmp_path, 0))
    plain = play_game(**GAME, net=net)
    with_ladder = play_game(**GAME, net=net, ladder=_ladder_file(tmp_path, 0.99))
    assert not np.array_equal(plain["q"], with_ladder["q"])
    kinds = {str(play_game(seed=s, riders=3, size=16, iterations=8, window=7, net=net, ladder=_ladder_file(tmp_path),
                           wall_blind_share=0.5)["ladder_kind"]) for s in range(8)}
    assert kinds == {"table", "wall_blind"}
    with pytest.raises(ValueError, match="one model"):
        play_game(**GAME, net=net, ladder=_ladder_file(tmp_path), straight=_table_file(tmp_path, 0.5))
    with pytest.raises(ValueError, match="needs --net"):
        play_game(**GAME, ladder=_ladder_file(tmp_path))


def test_other_agents_play_their_seats_and_give_no_samples():
    from agents.greedy_space.play import play as greedy
    from agents.mcts.train.generate import observation, other_seats
    from tron.optimized.rules import nb_step
    others = ["agents.greedy_space.play:play"] * 2
    d = play_game(**GAME, others=others)
    seats = [i for i, spec in enumerate(d["others"]) if spec]
    assert len(seats) == 2 and list(d["others"]) == other_seats(GAME["seed"], GAME["riders"], others)
    assert not set(d["rider"].tolist()) & set(seats) and len(d["rider"]) > 0
    board, heads, heading, alive, death = from_game(TronGame(n_riders=GAME["riders"], size=GAME["size"],
                                                             seed=GAME["seed"]))
    checked = 0
    for turn, moves in enumerate(d["moves"]):
        for i in seats:
            if alive[i]:
                assert ("forward", "left", "right").index(greedy(*observation(board, heads, heading, alive, i))) \
                    == moves[i]
                checked += 1
        nb_step(board, heads, heading, alive, death, turn, moves.astype(np.int32))
    assert checked >= 10
    assert other_seats(9, 4, others) == other_seats(9, 4, others) != other_seats(10, 4, [])


def test_the_search_options_off_are_the_game_before_them():
    """--leaf territory, --hostile 0 0 and --rollout 0 (the defaults) play the same game as before the options;
    switched on, the same seed plays another game."""
    plain = play_game(**GAME)
    off = play_game(**GAME, leaf="territory", hostile=(0, 0.0), rollout=0)
    for key in plain:
        np.testing.assert_array_equal(plain[key], off[key])
    on = play_game(**GAME, leaf="life", hostile=(1, 0.5), rollout=6)
    assert any(not np.array_equal(plain[k], on[k]) for k in plain if plain[k].shape == on[k].shape) or \
        any(plain[k].shape != on[k].shape for k in plain)
