"""Foveated inputs (13 Nov, Tiago: exact near, coarser far, never blank; the other riders' heads exact): for rider i of
a position, in its frame (forward = up, right = right; the window's convention):
  coarse  how full each block is, by band of Chebyshev distance from the head: 2x2 blocks for 8-15, 4x4 for 16-31,
          8x8 for 32-64 (cells of the band only; the exact 15x15 window covers 0-7);
  heads   the K nearest other living riders (torus steps): forward and right offsets / 64, distance / 128, their heading
          relative to ours (one-hot 4), present; zeros for missing slots.

    python fovea.py OUT_DIR SHARDS...     -> OUT_DIR/<shard name>: coarse (n, C) float16, heads (n, 8K) float16
"""
import os, sys
import numpy as np

N = 128
K = int(os.environ.get("FOVEA_K", "8"))   # 21 Nov, Tiago: why only 8? 15 = every other rider of 16
DR = np.array([-1, 0, 1, 0])
DC = np.array([0, 1, 0, -1])
BANDS = ((8, 15, 2), (16, 31, 4), (32, 64, 8))
LAYOUTS = {"fovea": BANDS, "u4": ((8, 64, 4),), "u2": ((8, 64, 2),)}   # the resolution ladder (13 Nov)
GK, GR = 4, 3          # glimpses: an exact (2 GR + 1)^2 patch around each of the GK nearest other heads, in our frame
GLIMPSE = GK * (2 * GR + 1) ** 2
BANDS = LAYOUTS[os.environ.get("FOVEA_LAYOUT", "fovea")]


def _band_index():
    """Frame cell -> coarse feature index (-1: the exact window, 0-7), and the number of band cells per feature."""
    fr, fc = np.divmod(np.arange(N * N), N)
    dr, dc = fr - N // 2, fc - N // 2
    d = np.maximum(np.abs(dr), np.abs(dc))
    idx = np.full(N * N, -1, np.int64)
    base = 0
    for lo, hi, b in BANDS:
        m = (d >= lo) & (d <= hi)
        key = (dr[m] // b) * 1000 + (dc[m] // b)
        uniq, inv = np.unique(key, return_inverse=True)
        idx[np.flatnonzero(m)] = base + inv
        base += len(uniq)
    counts = np.bincount(idx[idx >= 0], minlength=base)
    return idx, counts


BAND_IDX, BAND_COUNT = _band_index()
COARSE = len(BAND_COUNT)
HEADS = 8 * K


def frame_of(r0, c0, h0):
    """For every board cell (row-major), its index in the frame of a head at (r0, c0) heading h0."""
    r, c = np.divmod(np.arange(N * N), N)
    right = (h0 + 1) % 4
    dr = (r - r0 + N // 2) % N - N // 2
    dc = (c - c0 + N // 2) % N - N // 2
    f = dr * DR[h0] + dc * DC[h0]
    s = dr * DR[right] + dc * DC[right]
    return ((N // 2 - f) % N) * N + (N // 2 + s) % N, f, s


def features(board, heads, heading, alive, i, glimpse=False, frame=None):
    """(coarse (COARSE,), heads (HEADS,)[, glimpse (GLIMPSE,) uint8]) for rider i; glimpses: the patches around the
    nearest other heads, nearest first, cells read in our frame's orientation (forward up, right right)."""
    place, f, s = frame_of(int(heads[i, 0]), int(heads[i, 1]), int(heading[i]))
    cplace = place if frame is None else frame_of(*frame)[0]   # the exterior seen from an earlier frame (the root's)
    filled = cplace[board.ravel() != 0]
    fi = BAND_IDX[filled]
    coarse = np.bincount(fi[fi >= 0], minlength=COARSE) / BAND_COUNT
    out = np.zeros((K, 8), np.float32)
    others = [j for j in np.flatnonzero(alive) if j != i]
    if others:
        cells = heads[others, 0] * N + heads[others, 1]
        fo, so = f[cells], s[cells]
        dist = np.abs(fo) + np.abs(so)
        order = np.argsort(dist, kind="stable")[:K]
        for slot, k in enumerate(order):
            rel = (int(heading[others[k]]) - int(heading[i])) % 4
            out[slot, :4] = (fo[k] / 64, so[k] / 64, dist[k] / 128, 1.0)
            out[slot, 4 + rel] = 1.0
    if not glimpse:
        return coarse.astype(np.float32), out.ravel()
    g = np.zeros((GK, 2 * GR + 1, 2 * GR + 1), np.uint8)
    if others:
        h0 = int(heading[i]); right = (h0 + 1) % 4
        fo_, so_ = np.meshgrid(np.arange(GR, -GR - 1, -1), np.arange(-GR, GR + 1), indexing="ij")   # rows: ahead first
        dr = fo_ * DR[h0] + so_ * DR[right]
        dc = fo_ * DC[h0] + so_ * DC[right]
        for slot, k in enumerate(order[:GK]):
            r0, c0 = int(heads[others[k], 0]), int(heads[others[k], 1])
            g[slot] = board[(r0 + dr) % N, (c0 + dc) % N] != 0
    return coarse.astype(np.float32), out.ravel(), g.ravel()


def one(path, out):
    from tron.encoding import from_game
    from tron.engine import TronGame
    from tron.optimized.rules import nb_step
    dst = os.path.join(out, os.path.basename(path))
    if os.path.exists(dst):
        return
    d = np.load(path)
    moves = d["moves"].astype(np.int32)
    if "start_heads" in d.files:                 # varied_shards.py: a game from elsewhere, its own start
        heads = d["start_heads"].astype(np.int32).copy()
        heading = d["start_heading"].astype(np.int8).copy()
        board = np.zeros((N, N), np.uint8)
        board[heads[:, 0], heads[:, 1]] = 1
        alive, death = np.ones(len(heads), np.bool_), np.full(len(heads), -1, np.int32)
    else:
        board, heads, heading, alive, death = from_game(TronGame(n_riders=moves.shape[1], size=N, seed=int(d["seed"])))
    board |= d["obstacles"]
    turns, riders = d["turn"], d["rider"]
    coarse = np.zeros((len(turns), COARSE), np.float16)
    hd = np.zeros((len(turns), HEADS), np.float16)
    gl = np.zeros((len(turns), GLIMPSE), np.uint8)
    want = os.environ.get("FOVEA_GLIMPSE") == "1"
    order = np.argsort(turns, kind="stable")
    drift = int(os.environ.get("FOVEA_DRIFT", "0"))
    hist = [(heads.copy(), heading.copy())]
    dr_used = np.zeros(len(turns), np.int16)
    g = np.random.default_rng(int(d["seed"]) + 99)
    t = k = 0
    while k < len(order):
        while t < turns[order[k]]:
            t = nb_step(board, heads, heading, alive, death, t, moves[t])
            hist.append((heads.copy(), heading.copy()))
        while k < len(order) and turns[order[k]] == t:
            j = order[k]
            fr = None
            if drift:
                dd = int(g.integers(0, min(drift, t) + 1))
                dr_used[j] = dd
                hh, hg = hist[t - dd]
                fr = (int(hh[int(riders[j]), 0]), int(hh[int(riders[j]), 1]), int(hg[int(riders[j])]))
            r = features(board, heads, heading, alive, int(riders[j]), want, fr)
            coarse[j], hd[j] = r[0], r[1]
            if want:
                gl[j] = r[2]
            k += 1
    tmp = dst[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, coarse=coarse, heads=hd, drift=dr_used, **({"glimpse": gl} if want else {}))
    os.replace(tmp, dst)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    # spawned, not forked: a process whose Numba threads with OpenMP (the desktop's) dies when it forks
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "2")), mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(one, sys.argv[2:], [out] * len(sys.argv[2:])))
    print(f"{len(sys.argv) - 2} games; {COARSE} coarse + {HEADS} head features a sample", flush=True)
