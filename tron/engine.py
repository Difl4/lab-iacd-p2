"""Tron light-cycle game model.

Implements the rules from the project statement (section 3):

* the board is a wrapping (toroidal) grid, 128x128 by default, with no walls;
* every visited cell becomes a permanent trail, even after its rider dies;
* every living rider moves simultaneously with a relative move
  ("forward", "left" or "right"); reversing is impossible;
* a rider dies when it enters an existing trail, and all riders that claim the
  same cell on the same turn die; the cell still becomes a trail;
* the game ends when at most one rider is alive or the turn limit is reached;
* riders are ranked by survival time, with ties sharing the average rank.
"""

import time
from dataclasses import dataclass
from math import gcd, hypot

import numpy as np

DIRECTIONS = ("north", "east", "south", "west")  # clockwise order
DELTAS = {"north": (-1, 0), "east": (0, 1), "south": (1, 0), "west": (0, -1)}
MOVES = ("forward", "left", "right")

FREE = 0
OCCUPIED = 1
MOVE_LIMIT_S = 1.5   # a move's time limit: 1 s in spec section 4, 1.5 s from the 24 Nov results (staff, 23 Nov 2026)


def turn(direction, move):
    """Return the absolute heading after applying a relative move."""
    index = DIRECTIONS.index(direction)
    if move == "left":
        index -= 1
    elif move == "right":
        index += 1
    return DIRECTIONS[index % 4]


def relative_move(current, wanted):
    """Convert an absolute heading wish into a relative move.

    Returns None when `wanted` is the reverse of `current`, which is illegal.
    """
    for move in MOVES:
        if turn(current, move) == wanted:
            return move
    return None


def advance(row, col, direction, shape):
    """Move one cell in `direction`, wrapping around the torus."""
    dr, dc = DELTAS[direction]
    return (row + dr) % shape[0], (col + dc) % shape[1]


def torus_distance(a, b, size):
    """Euclidean distance between two points on a size x size torus."""
    dr = abs(a[0] - b[0]) % size
    dc = abs(a[1] - b[1]) % size
    return hypot(min(dr, size - dr), min(dc, size - dc))


def start_positions(n_riders, size, rng):
    """Spread riders on a regular lattice, each in its own row and column.

    Rider i sits at row i*s and column (k*i mod n)*s, where s = size/n and k is
    the multiplier (coprime with n) that maximises the distance to the nearest
    neighbour. Every rider then has the same space around it. The lattice is
    shifted at random, positions are shuffled between riders and every rider
    gets a random heading.
    """
    if not 1 <= n_riders <= size:
        raise ValueError(f"need between 1 and {size} riders, got {n_riders}")
    spacing = size / n_riders

    def lattice(k, offset_r=0.0, offset_c=0.0):
        return [
            (int(offset_r + i * spacing) % size,
             int(offset_c + ((k * i) % n_riders) * spacing) % size)
            for i in range(n_riders)
        ]

    def nearest(points):
        if len(points) < 2:
            return float("inf")
        return min(torus_distance(p, q, size)
                   for i, p in enumerate(points) for q in points[i + 1:])

    candidates = [k for k in range(1, max(n_riders, 2)) if gcd(k, n_riders) == 1]
    best_k = max(candidates, key=lambda k: nearest(lattice(k)))

    offset_r, offset_c = rng.uniform(0, size, size=2)
    points = lattice(best_k, offset_r, offset_c)
    order = rng.permutation(n_riders)
    headings = rng.integers(0, 4, size=n_riders)
    return [(*points[order[i]], DIRECTIONS[headings[i]]) for i in range(n_riders)]


@dataclass
class Rider:
    index: int
    name: str
    row: int
    col: int
    direction: str
    alive: bool = True
    death_turn: int | None = None  # turn on which the rider was eliminated
    incidents: int = 0  # illegal moves replaced by "forward"

    @property
    def position(self):
        return self.row, self.col, self.direction


class TronGame:
    """State of one free-for-all game.

    `board` follows the play() protocol: 0 is free, 1 is occupied. `owner`
    keeps which rider left each trail cell (-1 for free), only for display.
    """

    def __init__(self, n_riders=2, size=128, max_turns=2000, seed=None, names=None):
        self.size = size
        self.max_turns = max_turns
        self.rng = np.random.default_rng(seed)
        self.board = np.zeros((size, size), dtype=np.int8)
        self.owner = np.full((size, size), -1, dtype=np.int16)
        self.turn = 0

        names = names or [f"Player {i + 1}" for i in range(n_riders)]
        self.riders = []
        for i, (row, col, direction) in enumerate(start_positions(n_riders, size, self.rng)):
            self.riders.append(Rider(i, names[i], row, col, direction))
            self.board[row, col] = OCCUPIED
            self.owner[row, col] = i

    @property
    def alive(self):
        return [r for r in self.riders if r.alive]

    @property
    def over(self):
        return len(self.alive) <= 1 or self.turn >= self.max_turns

    def observation(self, index):
        """Arguments for play(board, position, opponent_heads) for one rider."""
        me = self.riders[index]
        opponents = [r.position for r in self.alive if r.index != index]
        return self.board.copy(), me.position, opponents

    def step(self, moves):
        """Play one simultaneous turn.

        `moves` maps rider index to "forward", "left" or "right". Missing or
        illegal moves are replaced by "forward" and counted as incidents.
        Returns the list of riders eliminated on this turn.
        """
        if self.over:
            raise RuntimeError("the game is already over")

        targets = {}
        for rider in self.alive:
            move = moves.get(rider.index, "forward")
            if move not in MOVES:
                rider.incidents += 1
                move = "forward"
            direction = turn(rider.direction, move)
            targets[rider.index] = (*advance(rider.row, rider.col, direction, self.board.shape),
                                    direction)

        claims = {}
        for row, col, _ in targets.values():
            claims[(row, col)] = claims.get((row, col), 0) + 1

        self.turn += 1
        eliminated = []
        for index, (row, col, direction) in targets.items():
            rider = self.riders[index]
            if self.board[row, col] == OCCUPIED or claims[(row, col)] > 1:
                rider.alive = False
                rider.death_turn = self.turn
                eliminated.append(rider)
            rider.row, rider.col, rider.direction = row, col, direction

        # Cells crossed during a fatal move still become trails; a cell that was
        # already a trail keeps its original owner.
        for index, (row, col, _) in targets.items():
            if self.board[row, col] == FREE:
                self.owner[row, col] = index
            self.board[row, col] = OCCUPIED
        return eliminated

    def ranking(self):
        """Final ranks as a list of (rider, rank), best first.

        A rider eliminated later ranks higher; riders eliminated on the same
        turn, and all riders alive at the end, share the average of their ranks.
        """
        def survival(rider):
            return float("inf") if rider.alive else rider.death_turn

        ordered = sorted(self.riders, key=survival, reverse=True)
        result = []
        position = 0
        while position < len(ordered):
            group = [r for r in ordered if survival(r) == survival(ordered[position])]
            rank = position + (len(group) + 1) / 2
            result.extend((r, rank) for r in group)
            position += len(group)
        return result


def think(play, observation, timeout=MOVE_LIMIT_S):
    """One play(board, position, opponent_heads) call: (move, seconds taken), the move None when the
    tournament would count an incident (a timeout, exception or illegal result). Runs in a worker process too."""
    start = time.perf_counter()
    try:
        move = play(*observation)
    except Exception:   # any failure of the agent's code is an incident, as in the tournament
        move = None
    elapsed = time.perf_counter() - start
    if move not in MOVES or elapsed > timeout:
        move = None
    return move, elapsed


def ask_agent(play, game, index, timeout=MOVE_LIMIT_S):
    """Call an agent's play(board, position, opponent_heads) for one rider: (move, seconds taken).

    Like the tournament engine, a timeout, exception or illegal result counts as
    an incident and the rider plays "forward".
    """
    move, elapsed = think(play, game.observation(index), timeout)
    if move is None:
        game.riders[index].incidents += 1
        move = "forward"
    return move, elapsed


def play_game(agents, size=128, max_turns=2000, seed=None, timeout=MOVE_LIMIT_S):
    """Play a headless game between play() functions; returns the finished game."""
    game = TronGame(n_riders=len(agents), size=size, max_turns=max_turns, seed=seed)
    while not game.over:
        game.step({r.index: ask_agent(agents[r.index], game, r.index, timeout)[0] for r in game.alive})
    return game
