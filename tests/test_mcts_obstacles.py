"""Training games on boards with pre-filled cells: tight spaces without changing the rules."""

import numpy as np
import pytest

from agents.mcts.train.board import replay
from agents.mcts.train.generate import play_game
from agents.mcts.train.obstacles import CLEAR, obstacles
from tron.encoding import from_game
from tron.engine import TronGame
from tron.optimized.rules import nb_ranks, nb_step

GAME = dict(seed=5, riders=4, size=32, iterations=30, window=15)


def _starts(seed, riders, size):
    return from_game(TronGame(n_riders=riders, size=size, seed=seed))[1]


def _far_from_starts(mask, heads, size):
    for r, c in heads:
        rows = [(r + d) % size for d in range(-CLEAR, CLEAR + 1)]
        cols = [(c + d) % size for d in range(-CLEAR, CLEAR + 1)]
        if mask[np.ix_(rows, cols)].any():
            return False
    return True


def test_no_obstacles_is_the_empty_board():
    heads = _starts(5, 17, 128)
    assert not obstacles("none", 5, 128, heads).any()
    d = play_game(**GAME)
    assert not d["obstacles"].any() and str(d["obstacle_kind"]) == "none"


@pytest.mark.parametrize("seed", range(20))
def test_ring_is_one_full_row_and_column_clear_of_every_start(seed):
    heads = _starts(seed, 17, 128)
    mask = obstacles("ring", seed, 128, heads)
    assert mask.sum() == 2 * 128 - 1
    assert (mask.all(axis=1).sum(), mask.all(axis=0).sum()) == (1, 1)
    assert _far_from_starts(mask, heads, 128)


@pytest.mark.parametrize("seed", range(20))
def test_walls_are_seeded_segments_clear_of_every_start(seed):
    heads = _starts(seed, 17, 128)
    mask = obstacles("walls:24", seed, 128, heads)
    assert 24 * 4 <= mask.sum() <= 24 * 32
    assert _far_from_starts(mask, heads, 128)
    np.testing.assert_array_equal(mask, obstacles("walls:24", seed, 128, heads))
    assert (mask != obstacles("walls:24", seed + 1, 128, _starts(seed + 1, 17, 128))).any()
    assert obstacles("walls:4", seed, 128, heads).sum() < mask.sum()


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValueError):
        obstacles("maze", 5, 128, _starts(5, 17, 128))


@pytest.mark.parametrize("kind", ["ring", "walls:12"])
def test_a_game_with_obstacles_is_played_on_them_and_replays_to_its_ranks(kind):
    d = play_game(**GAME, obstacles=kind)
    assert str(d["obstacle_kind"]) == kind
    mask = d["obstacles"]
    assert mask.any() and _far_from_starts(mask, _starts(GAME["seed"], GAME["riders"], GAME["size"]), GAME["size"])
    _, board, *_ = next(replay(GAME["seed"], d["moves"], GAME["size"], mask))
    assert (board[mask == 1] == 1).all()                           # the stored game rebuilds on its obstacles
    b, h, hd, al, death = from_game(TronGame(n_riders=GAME["riders"], size=GAME["size"], seed=GAME["seed"]))
    b |= mask
    turn = 0
    for row in d["moves"]:
        turn = nb_step(b, h, hd, al, death, turn, row.astype(np.int32))
    np.testing.assert_allclose(nb_ranks(al, death), d["final_ranks"])
    plain = play_game(**GAME)
    assert len(plain["moves"]) != len(d["moves"]) or (plain["moves"] != d["moves"]).any()   # they changed the game


def _rooms(mask, heads):
    """Free-cell components of the board (obstacles + start cells) and the riders' heads in each."""
    from collections import deque
    n = mask.shape[0]
    free = mask == 0
    for r, c in heads:
        free[r, c] = False
    lab = np.zeros((n, n), np.int32)
    k = 0
    for r0, c0 in zip(*np.nonzero(free)):
        if lab[r0, c0]:
            continue
        k += 1
        lab[r0, c0] = k
        todo = deque([(r0, c0)])
        while todo:
            r, c = todo.popleft()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = (r + dr) % n, (c + dc) % n
                if free[rr, cc] and not lab[rr, cc]:
                    lab[rr, cc] = k
                    todo.append((rr, cc))
    rooms = {}
    for i, (r, c) in enumerate(heads):
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            k = lab[(r + dr) % n, (c + dc) % n]
            if k:
                rooms.setdefault(int(k), set()).add(i)
    return len(set(lab[lab > 0].tolist())), rooms


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("grid", [2, 3])
def test_closed_rooms_split_the_board_and_share_the_riders(seed, grid):
    heads = _starts(seed, 17, 128)
    mask = obstacles(f"rooms:{grid}:0", seed, 128, heads)
    assert _far_from_starts(mask, heads, 128)
    count, rooms = _rooms(mask, heads)
    assert count == grid * grid                          # closed: every room its own region
    assert sum(len(v) for v in rooms.values()) == 17
    assert max(len(v) for v in rooms.values()) >= 2      # riders share a room


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("doors", [1, 3])
def test_rooms_with_doors_are_one_region_and_more_doors_open_more_cells(seed, doors):
    heads = _starts(seed, 17, 128)
    mask = obstacles(f"rooms:3:{doors}", seed, 128, heads)
    assert _rooms(mask, heads)[0] == 1
    assert mask.sum() < obstacles("rooms:3:0", seed, 128, heads).sum()
    if doors == 3:
        assert mask.sum() < obstacles("rooms:3:1", seed, 128, heads).sum()


def test_mix_draws_a_kind_per_seed_and_says_which():
    from agents.mcts.train.obstacles import choose
    kinds = {choose("mix", s) for s in range(200)}
    assert {k.split(":")[0] for k in kinds} == {"none", "walls", "built"}       # straight rooms and rings: not drawn
    assert {k for k in kinds if k.startswith("built")} == {"built:open", "built:almost", "built:closed"}
    assert choose("mix", 7) == choose("mix", 7) and choose("walls:5", 7) == "walls:5"
    d = play_game(**GAME, obstacles="mix")
    assert str(d["obstacle_kind"]) == choose("mix", GAME["seed"])


@pytest.fixture
def library(tmp_path):
    """Stored games to take real trail structures from (generate.py's files)."""
    for seed in (11, 12):
        np.savez_compressed(tmp_path / f"seed_{seed:06d}.npz", **play_game(**{**GAME, "seed": seed}))
    return tmp_path


def _trail_board(library, spec, size):
    _, src, turn = spec.split(":")
    with np.load(library / f"seed_{int(src):06d}.npz") as d:
        for t, board, *_ in replay(int(src), d["moves"], size, d["obstacles"]):
            if t == int(turn):
                return board.copy()


def test_trails_are_a_real_games_trails_moved_and_clear_of_the_starts(library):
    from agents.mcts.train.obstacles import MIN_ROOM, choose, layout
    from tron.optimized.fill import nb_region
    for seed in range(8):
        drawn = choose("trails", seed, library)
        assert drawn.startswith("trails:") and drawn == choose("trails", seed, library)
        heads = _starts(seed, GAME["riders"], GAME["size"])
        spec, mask = layout("trails", seed, GAME["size"], heads, library)
        assert spec.split(":")[1] == drawn.split(":")[1] and int(spec.split(":")[2]) <= int(drawn.split(":")[2])
        np.testing.assert_array_equal(mask, obstacles(spec, seed, GAME["size"], heads, library))   # rebuilt
        assert mask.any() and _far_from_starts(mask, heads, GAME["size"])
        source = _trail_board(library, spec, GAME["size"])
        moved = [np.roll(np.rot90(b, k), (dr, dc), (0, 1)) for b in (source, source[:, ::-1]) for k in range(4)
                 for dr in range(GAME["size"]) for dc in range(GAME["size"])]
        assert any(((mask == 1) <= (m == 1)).all() for m in moved)    # only cells of that position's trails
        board = mask.copy()
        for r, c in heads:
            board[r, c] = 1
        for r, c in heads:
            assert nb_region(board, r, c).sum() >= min(MIN_ROOM, GAME["size"] ** 2 // 8)


def test_a_game_on_real_trails_replays_and_mix_uses_them(library):
    from agents.mcts.train.obstacles import choose, layout
    d = play_game(**GAME, obstacles="trails", obstacle_games=str(library))
    heads = _starts(GAME["seed"], GAME["riders"], GAME["size"])
    assert str(d["obstacle_kind"]) == layout("trails", GAME["seed"], GAME["size"], heads, library)[0]
    assert d["obstacles"].any()
    _, board, *_ = next(replay(GAME["seed"], d["moves"], GAME["size"], d["obstacles"]))
    assert (board[d["obstacles"] == 1] == 1).all()
    assert any(choose("mix", s, library).startswith("trails:") for s in range(50))
    assert not any(choose("mix", s).startswith("trails") for s in range(200))   # no library, no trails


def _shares(mask, heads):
    """Per rider: (its start region's cells, riders in it, the region is closed off from most of the board)."""
    from tron.optimized.fill import nb_region
    board = mask.copy()
    for r, c in heads:
        board[r, c] = 1
    free = int((board == 0).sum())
    regions = [nb_region(board, int(r), int(c)) for r, c in heads]
    return [(int(g.sum()), 1 + sum((g & h).any() for j, h in enumerate(regions) if j != i), g.sum() < 0.9 * free)
            for i, g in enumerate(regions)]


@pytest.mark.parametrize("mode", ["open", "almost", "closed"])
def test_built_walls_are_new_each_seed_clear_of_the_starts_and_never_box_a_rider_alone(mode):
    from agents.mcts.train.obstacles import MIN_ROOM
    for seed in range(6):
        heads = _starts(seed, 17, 128)
        mask = obstacles(f"built:{mode}", seed, 128, heads)
        assert _far_from_starts(mask, heads, 128)
        np.testing.assert_array_equal(mask, obstacles(f"built:{mode}", seed, 128, heads))
        assert (mask != obstacles(f"built:{mode}", seed + 100, 128, heads)).any()     # different every seed
        for cells, riders, closed in _shares(mask, heads):
            assert cells >= MIN_ROOM and not (closed and riders == 1)


def test_built_open_and_almost_shut_nobody_in_closed_shuts_most_in_with_company():
    shares, fill = {}, {}
    for mode in ("open", "almost", "closed"):
        rows, f = [], []
        for seed in range(6):
            heads = _starts(seed, 17, 128)
            mask = obstacles(f"built:{mode}", seed, 128, heads)
            rows += _shares(mask, heads)
            f.append(mask.mean())
        shares[mode] = np.mean([closed and riders >= 2 for _, riders, closed in rows])
        fill[mode] = np.mean(f)
        if mode != "closed":
            assert not any(closed for _, _, closed in rows)
    assert fill["open"] < fill["almost"]
    assert shares["closed"] >= 0.5


def test_real_trails_never_leave_a_rider_alone_in_a_closed_pocket(library):
    from agents.mcts.train.obstacles import layout
    for seed in range(8):
        heads = _starts(seed, GAME["riders"], GAME["size"])
        _, mask = layout("trails", seed, GAME["size"], heads, library)
        assert not any(closed and riders == 1 for _, riders, closed in _shares(mask, heads))


def test_a_layout_shutting_one_rider_in_alone_is_refused_two_together_are_fine():
    from agents.mcts.train.obstacles import acceptable
    heads = np.array([[20, 20], [20, 40], [90, 90]])
    box = np.zeros((128, 128), np.uint8)
    box[5, 5:60] = box[35, 5:60] = 1
    box[5:36, 5] = box[5:36, 59] = 1                      # a closed box around riders 0 and 1
    assert acceptable(box, heads)
    alone = box.copy()
    alone[5:36, 30] = 1                                   # split it: each of them alone in half
    assert not acceptable(alone, heads)
    tiny = np.zeros((128, 128), np.uint8)
    tiny[85, 85:96] = tiny[95, 85:96] = 1
    tiny[85:96, 85] = tiny[85:96, 95] = 1                 # rider 2 in 81 cells, below MIN_ROOM
    assert not acceptable(tiny, heads)
