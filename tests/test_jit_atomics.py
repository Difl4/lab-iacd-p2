"""tron.optimized._jit atomics: exact under 8 workers of a parallel loop (agents/mcts shared tree, 21 Nov)."""
import numpy as np

from tron.optimized._jit import atomic_add, atomic_cas, njit, prange


@njit(parallel=True)
def _count(ints, floats, ids):
    for w in prange(8):
        for k in range(ids.shape[0]):                # the index read from memory, so no loop folding
            atomic_add(ints, ids[k], 1)
            atomic_add(floats, ids[k], 0.5)


@njit(parallel=True)
def _claim(slots):
    won = np.zeros(8, np.int64)
    for w in prange(8):
        for k in range(slots.shape[0]):
            if atomic_cas(slots, k, -1, w) == -1:
                won[w] += 1
    return won


def test_atomic_adds_lose_nothing_under_eight_workers():
    ints, floats = np.zeros(2, np.int64), np.zeros(2, np.float64)
    ids = np.zeros(200_000, np.int64)
    ids[1::2] = 1
    _count(ints, floats, ids)
    assert ints.tolist() == [800_000, 800_000] and floats.tolist() == [400_000.0, 400_000.0]


def test_compare_and_swap_gives_each_slot_to_exactly_one_worker():
    slots = np.full(100_000, -1, np.int32)
    won = _claim(slots)
    assert won.sum() == len(slots) and np.all(slots >= 0) and np.all(slots < 8)
    assert all(int((slots == w).sum()) == won[w] for w in range(8))


def test_atomic_add_returns_the_old_value():
    @njit
    def bump(a):
        return atomic_add(a, 0, 5), a[0]
    assert bump(np.array([7], np.int64)) == (7, 12)
