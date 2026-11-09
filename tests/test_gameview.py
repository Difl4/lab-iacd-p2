"""The report player's game data rebuilds exactly the game the engine played."""

import numpy as np

from experiments.gameview import frames, moves_from_record
from tron.engine import MOVES, TronGame


def _random_game(seed, riders=5, size=16, turns=40):
    """A game of random legal-or-not moves, played by the reference engine: its record and the engine itself."""
    rng = np.random.default_rng(seed)
    game = TronGame(n_riders=riders, size=size, seed=seed)
    moves = []
    for _ in range(turns):
        if game.over:
            break
        row = rng.integers(0, 3, riders)
        alive = [r.alive for r in game.riders]
        moves.append("".join("FLR"[m] if a else "-" for m, a in zip(row, alive)))
        game.step({i: MOVES[m] for i, (m, a) in enumerate(zip(row, alive)) if a})
    return {"seed": seed, "size": size, "moves": moves}, game


def _rebuild(data, upto):
    owner = np.full(data["n"] * data["n"], -1)
    for idx, who in data["base"]:
        owner[idx] = who
    heads = {}
    for step in data["steps"][:upto]:
        for who, idx in zip(step["cells"][::2], step["cells"][1::2]):
            if owner[idx] < 0:
                owner[idx] = who
            heads[who] = idx
    return owner.reshape(data["n"], data["n"]), heads


def test_the_cells_and_heads_are_the_engines():
    for seed in range(6):
        record, game = _random_game(seed)
        data = frames(record["seed"], moves_from_record(record), record["size"])
        owner, heads = _rebuild(data, len(data["steps"]))
        assert np.array_equal(owner >= 0, game.board == 1)
        for r in game.riders:
            assert heads.get(r.index, data["start"][r.index]) == r.row * record["size"] + r.col


def test_a_window_of_turns_starts_from_the_board_of_its_first_turn():
    record, game = _random_game(3, turns=30)
    moves = moves_from_record(record)
    whole = frames(record["seed"], moves, record["size"])
    late = frames(record["seed"], moves, record["size"], first=12)
    owner_all, _ = _rebuild(whole, len(whole["steps"]))
    owner_late, _ = _rebuild(late, len(late["steps"]))
    assert late["first"] == 12 and len(late["steps"]) == len(whole["steps"]) - 12
    assert np.array_equal(owner_all, owner_late)


def test_deaths_are_reported_on_the_turn_the_rider_dies():
    record, game = _random_game(1, riders=6, size=10, turns=60)
    data = frames(record["seed"], moves_from_record(record), record["size"])
    died = {who: k + 1 for k, step in enumerate(data["steps"]) for who in step["dead"]}
    for r in game.riders:
        if not r.alive:
            assert died[r.index] == r.death_turn


def test_explicit_starts_replay_a_game_from_another_server():
    """A transcript gives starts, not a seed: given the engine's own starts, the result is the same game."""
    from tron.encoding import from_game
    record, game = _random_game(4, riders=4, size=12, turns=40)
    _, heads, heading, _, _ = from_game(TronGame(n_riders=4, size=12, seed=4))
    moves = moves_from_record(record)
    seeded = frames(4, moves, 12)
    given = frames(None, moves, 12, start=(heads, heading))
    assert seeded == given
