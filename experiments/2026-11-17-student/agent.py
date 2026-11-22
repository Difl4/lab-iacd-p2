"""The MCTS with the student as its leaf value (agents/mcts/student.py), for paired games against the MCTS as it is.

    seat: experiments.2026-11-17-student.agent:play      (MCTS_NET as the MCTS; MCTS_STUDENT = export.py's file,
                                                          MCTS_STUDENT_CTX = the run5 root CNN, MCTS_STUDENT_CHARGE)

The context (contexts.py: the root CNN's numbers for each rider) needs who laid each trail cell, which play() is not
told: the tracker follows every rider from the first turn, a head's previous cell being the one behind it, and keeps
17 slots as in training. Every MCTS_STUDENT_EVERY turns (default 1) it hands the newest position to a background
thread once the previous one is done; the newest finished context is used until the next. Without one (the first
turns, or a rider the tracker lost) the search scores leaves by territory as usual.

Where the CNN runs is chosen at import from the machine (hardware(); 19 Nov, cadence.py on 8 pinned cores): a GPU
that gives the CPU's numbers faster takes it, once per position at the start of the move (inside the move's budget,
so the root's context is the current turn's), beside a tree on every core; otherwise one core is
kept for it (MCTS_THREADS = cores - 1 unless set: 8 trees + a CPU CNN thread lost 42% of the search, 7 + 1 lost 17%).
MCTS_STUDENT_DEVICE=cpu|cuda forces it. The thread's work is charged to this agent only when it shares the trees'
cores (MCTS_THREADS set from outside, CPU): MCTS_STUDENT_CHARGE seconds (default 0.12) come off every move.

One tracker serves every student seat of a game in the process (tron.evaluate plays all seats in one process; all
see the same board in a turn).
"""
import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

os.environ.setdefault("HSA_ENABLE_SDMA", "0")    # AMD GPUs (ROCm): without it the 780M failed kernel launches

HERE = Path(__file__).resolve().parent
DEPS = Path(os.environ.get("MCTS_STUDENT_DEPS", HERE.parent))   # where 2026-11-10-root-cnn's code is (not on main)
sys.path[:0] = [str(HERE), str(DEPS / "2026-11-10-root-cnn"), str(HERE.parent / "2026-11-08-board-variants")]

from agents.mcts import play as P  # noqa: E402
from agents.mcts import student as S  # noqa: E402
from tron.encoding import DC, DR  # noqa: E402

SLOTS = 17


def every():
    return int(os.environ.get("MCTS_STUDENT_EVERY", "1"))


def choose(cores, threads_set, gpu):
    """The CNN's device, the trees and whether to charge the thread, from the machine: gpu = None (no usable GPU) or
    (max abs difference to the CPU's numbers, GPU seconds per position, CPU seconds per position)."""
    if gpu is not None and gpu[0] < 1e-3 and gpu[1] < gpu[2]:
        return {"device": "cuda", "threads": None, "charge": False}
    if threads_set:
        return {"device": "cpu", "threads": None, "charge": True}
    return {"device": "cpu", "threads": max(1, cores - 1), "charge": False}


def probe_gpu(cnn_path, snap):
    """(difference, gpu s, cpu s) for the CNN on snap's position, or None when torch has no GPU or it fails."""
    import torch
    import contexts as C
    if not torch.cuda.is_available():
        return None
    if torch.version.hip:
        torch.backends.cudnn.enabled = False     # MIOpen found no algorithm for the 780M's convolutions
    torch.set_num_threads(1)
    pos = position_of(*snap)
    try:
        timed = {}
        for dev in ("cpu", "cuda"):
            model, feats = C.load(cnn_path, dev)
            C.context_rows([pos], model, feats, dev)                  # warm-up: kernels compiled
            t0 = time.perf_counter()
            v = C.context_rows([pos], model, feats, dev)
            timed[dev] = (np.asarray(v, np.float64), time.perf_counter() - t0)
        return float(np.abs(timed["cpu"][0] - timed["cuda"][0]).max()), timed["cuda"][1], timed["cpu"][1]
    except Exception as e:  # noqa: BLE001 - any GPU failure (driver, kernel, memory) means the CPU, never no move
        print(f"student CNN: GPU unusable ({type(e).__name__}: {e}); CPU", file=sys.stderr)
        return None


_hw = {}


def hardware(cnn_path, snap):
    """choose() for this machine, once per process; sets MCTS_THREADS when a core is kept for the CNN."""
    if not _hw:
        forced = os.environ.get("MCTS_STUDENT_DEVICE", "")
        gpu = None if forced == "cpu" else probe_gpu(cnn_path, snap)
        if forced == "cuda" and gpu is not None:
            gpu = (0.0, 0.0, 1.0)
        _hw.update(choose(len(os.sched_getaffinity(0)), bool(os.environ.get("MCTS_THREADS")), gpu), gpu=gpu)
        if _hw["threads"]:
            os.environ["MCTS_THREADS"] = str(_hw["threads"])
    return _hw


class Tracker:
    """Every rider's slot, head and trail cells since the first turn."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.game = None
        self.turn = -1
        self.filled = -1
        self.lost = False

    def observe(self, b, heads, heading):
        """Called with every play() call's arrays: advances one turn when the board has grown."""
        filled = int(np.count_nonzero(b))
        if self.game is None or filled < self.filled or filled == len(heads) and self.turn > 0:
            self._start(b, heads, heading, filled)
            return
        if filled == self.filled:
            return
        self.filled = filled
        self.turn += 1
        if self.lost:
            return
        n = b.shape[0]
        new_alive = np.zeros(SLOTS, np.bool_)
        for r, c, h in zip(heads[:, 0], heads[:, 1], heading):
            pr, pc = (int(r) - int(DR[h])) % n, (int(c) - int(DC[h])) % n
            hit = np.flatnonzero(self.alive & (self.heads[:, 0] == pr) & (self.heads[:, 1] == pc))
            if len(hit) != 1:
                self.lost = True
                return
            k = int(hit[0])
            self.heads[k] = (r, c)
            self.heading[k] = h
            self.who[r, c] = k
            new_alive[k] = True
        self.alive = new_alive

    def _start(self, b, heads, heading, filled):
        n = b.shape[0]
        self.game = object()
        self.turn = 0
        self.filled = filled
        self.lost = len(heads) > SLOTS or filled != len(heads)       # we only follow games from their first turn
        self.heads = np.zeros((SLOTS, 2), np.int64)
        self.heading = np.zeros(SLOTS, np.int64)
        self.alive = np.zeros(SLOTS, np.bool_)
        self.who = np.full((n, n), -1, np.int8)
        if self.lost:
            return
        for k, (r, c, h) in enumerate(zip(heads[:, 0], heads[:, 1], heading)):
            self.heads[k] = (r, c)
            self.heading[k] = h
            self.alive[k] = True
            self.who[r, c] = k

    def snapshot(self, b):
        """Copies of what position() needs: cheap, taken in the move; the Voronoi map is left to the thread."""
        return b.copy(), self.who.copy(), self.heads.copy(), self.heading.copy(), self.alive.copy()

    def position(self, b):
        """cutgate.position's form for the root CNN."""
        return position_of(*self.snapshot(b))

    def slot_of(self, r, c):
        hit = np.flatnonzero(self.alive & (self.heads[:, 0] == r) & (self.heads[:, 1] == c))
        return int(hit[0]) if len(hit) == 1 else -1


def position_of(b, who, heads, heading, alive):
    from leafbench import voronoi
    owner = voronoi(b, heads.astype(np.int32), alive)[0].astype(np.int8)
    return dict(owner=owner, trail=who, heads=heads, heading=heading, alive=alive,
                target=np.zeros((5, b.shape[0], b.shape[0]), np.int8))


class Student:
    def __init__(self, weights, cnn, charge):
        self.w = S.load_student(weights)
        self.contextless = len(self.w[8]) == 0          # trained without --context: no CNN, no thread, no charge
        self.cnn_path = cnn
        self.charge = 0.0 if self.contextless else charge
        self.tracker = Tracker()
        self.pool = ThreadPoolExecutor(1)
        self.lock = threading.Lock()
        self.pending = None
        self.ctx = None              # (game, turn, (SLOTS, CTX))
        self.model = None
        self.device = None
        self.stats = {"moves": 0, "with_context": 0, "lost_games": 0, "staleness": []}

    def _load(self, snap):
        import torch
        import contexts as C
        torch.set_num_threads(1)
        hw = hardware(self.cnn_path, snap)
        self.device = hw["device"]
        if not hw["charge"] and "MCTS_STUDENT_CHARGE" not in os.environ:
            self.charge = 0.0
        self.model = C.load(self.cnn_path, self.device)

    def _compute(self, game, turn, snap):
        import contexts as C
        if self.model is None:
            self._load(snap)
        model, feats = self.model
        v = C.context_rows([position_of(*snap)], model, feats, self.device)[0]
        with self.lock:
            self.ctx = (game, turn, v.astype(np.float32))

    def observe(self, b, heads, heading):
        if self.contextless:
            return
        if self.pending is not None and self.pending.done() and self.pending.exception() is not None:
            raise self.pending.exception()          # never a silent fall back to territory for the whole game
        t = self.tracker
        before = t.game
        t.observe(b, heads, heading)
        if t.game is not before:
            with self.lock:
                self.ctx = None
        if not t.lost and t.turn % every() == 0 and (self.pending is None or self.pending.done()) \
                and getattr(self, "_asked", None) != (t.game, t.turn):
            self._asked = (t.game, t.turn)
            if self.device == "cuda":            # ~0.07 s inside this move's own budget: the context is this turn's
                self._compute(t.game, t.turn, t.snapshot(b))
            else:
                self.pending = self.pool.submit(self._compute, t.game, t.turn, t.snapshot(b))

    def root(self, b, heads, heading, alive):
        t = self.tracker
        self.stats["moves"] += 1
        if self.contextless:
            place = S.frame_place(int(heads[0, 0]), int(heads[0, 1]), int(heading[0]))
            return (b.copy(), place, S.root_base(b, place, np.zeros(0, np.float32), self.w)) + self.w
        with self.lock:
            ctx = self.ctx
        if t.lost or ctx is None or ctx[0] is not t.game:
            return None
        k = t.slot_of(int(heads[0, 0]), int(heads[0, 1]))
        if k < 0:
            return None
        self.stats["with_context"] += 1
        self.stats["staleness"].append(t.turn - ctx[1])
        place = S.frame_place(int(heads[0, 0]), int(heads[0, 1]), int(heading[0]))
        base = S.root_base(b, place, ctx[2][k], self.w)
        return (b.copy(), place, base) + self.w


_students = {}


def _student(suffix=""):
    """The student of MCTS_STUDENT (play) or MCTS_STUDENT_B (play_b: a second one in the same game, for gates)."""
    key = (os.environ["MCTS_STUDENT" + suffix],
           os.environ.get("MCTS_STUDENT_CTX" + suffix) or os.environ.get("MCTS_STUDENT_CTX", ""))   # one CNN serves both
    if key not in _students:
        _students[key] = Student(*key, float(os.environ.get("MCTS_STUDENT_CHARGE", "0.12")))
    return _students[key]


def play(board, position, opponent_heads):
    return P._play(board, position, opponent_heads, "MCTS_NET", student=_student())


def play_b(board, position, opponent_heads):
    """play() with the student in MCTS_STUDENT_B (main's net and opponent model, as play)."""
    return P._play(board, position, opponent_heads, "MCTS_NET", student=_student("_B"))


def _warm():
    """Compile the search with the student(s) at import (never inside play()): a 128 board, two riders."""
    if not os.environ.get("MCTS_STUDENT") or P.net() is None:
        return
    if os.environ.get("MCTS_STUDENT_B"):
        sb = _student("_B")
        _warm_search(sb, np.zeros(len(sb.w[8]), np.float32))
    s = _student()
    if s.contextless:
        _warm_search(s, np.zeros(0, np.float32))
        return
    b = np.zeros((S.N, S.N), np.uint8)
    tr = Tracker()                               # the Voronoi map's compile and the CNN's first forward, now too
    h0 = np.array([[10, 10], [60, 60]], np.int32)
    b[h0[:, 0], h0[:, 1]] = 1
    tr.observe(b, h0, np.zeros(2, np.int8))
    s._load(tr.snapshot(b))                      # the machine probed, torch and the CNN loaded now, not in a move
    s._compute(None, -1, tr.snapshot(b))
    s.ctx = None
    _warm_search(s, np.zeros(len(s.w[8]), np.float32))


def _warm_search(s, ctx):
    """The search with this student compiled, both opponent-model variants, and one leaf."""
    b = np.zeros((S.N, S.N), np.uint8)
    heads = np.array([[10, 10], [60, 60]], np.int32)
    b[heads[:, 0], heads[:, 1]] = 1
    heading, alive = np.zeros(2, np.int8), np.ones(2, np.bool_)
    place = S.frame_place(10, 10, 0)
    base = S.root_base(b, place, ctx, s.w)
    tup = (b.copy(), place, base) + s.w
    tree = P.new_forest(P.threads(), 64, 1)
    P._search(tree, b, heads, heading, alive, 4, P.net(), with_student=tup)                # no opponent table
    P._search(tree, b, heads, heading, alive, 4, P.net(), None, P.straight_table(0.5), np.zeros(2, np.int32),
              with_student=tup)
    S.student_value(b, b, heads, heading, alive, 0, 2, place, base, s.w)


_warm()
