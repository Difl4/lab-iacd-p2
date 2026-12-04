"""Root priors from the foveated MLP (14 Nov game test): the rider's exact 15x15 window (net1's input channels), the
alive count, the board beyond radius 7 as 4x4-block fullness (radius 8 to 64, the u4 layout) and the 8 nearest other
heads, into an MLP whose move probabilities replace net1's at a fresh root. NumPy only; one call per move (~ms).

Weights: an .npz from export() (fovea_train.py's .pt: w0, b0, w1, b1, wp, bp).
"""
import numpy as np

N, K = 128, 8
DR = np.array([-1, 0, 1, 0])
DC = np.array([0, 1, 0, -1])
LO, HI, BLOCK = 8, 64, 4
CROP = 15


def _band_index():
    fr, fc = np.divmod(np.arange(N * N), N)
    dr, dc = fr - N // 2, fc - N // 2
    d = np.maximum(np.abs(dr), np.abs(dc))
    idx = np.full(N * N, -1, np.int64)
    m = (d >= LO) & (d <= HI)
    key = (dr[m] // BLOCK) * 1000 + (dc[m] // BLOCK)
    uniq, inv = np.unique(key, return_inverse=True)
    idx[np.flatnonzero(m)] = inv
    return idx, np.bincount(idx[idx >= 0], minlength=len(uniq))


BAND_IDX, BAND_COUNT = _band_index()
_R, _C = np.divmod(np.arange(N * N), N)


def frame_of(r0, c0, h0):
    right = (h0 + 1) % 4
    dr = (_R - r0 + N // 2) % N - N // 2
    dc = (_C - c0 + N // 2) % N - N // 2
    f = dr * DR[h0] + dc * DC[h0]
    s = dr * DR[right] + dc * DC[right]
    return ((N // 2 - f) % N) * N + (N // 2 + s) % N, f, s


def exterior_and_heads(board, heads, heading, alive, i):
    place, f, s = frame_of(int(heads[i, 0]), int(heads[i, 1]), int(heading[i]))
    fi = BAND_IDX[place[board.ravel() != 0]]
    coarse = np.bincount(fi[fi >= 0], minlength=len(BAND_COUNT)) / BAND_COUNT
    out = np.zeros((K, 8), np.float32)
    others = [j for j in np.flatnonzero(alive) if j != i]
    if others:
        cells = heads[others, 0] * N + heads[others, 1]
        fo, so = f[cells], s[cells]
        dist = np.abs(fo) + np.abs(so)
        for slot, k in enumerate(np.argsort(dist, kind="stable")[:K]):
            out[slot, :4] = (fo[k] / 64, so[k] / 64, dist[k] / 128, 1.0)
            out[slot, 4 + (int(heading[others[k]]) - int(heading[i])) % 4] = 1.0
    # the training inputs were stored as bytes (exterior) and float16 (heads)
    return np.rint(coarse * 255) / 255, out.ravel().astype(np.float16).astype(np.float32)


def inputs(board, heads, heading, alive, i, window_input):
    """window_input: nb_net_input(board, heads, heading, alive, i, 15) (the window, then alive / 17)."""
    c, h = exterior_and_heads(board, heads, heading, alive, i)
    return np.concatenate([window_input, c, h]).astype(np.float32)


_loaded = {}


def load(path):
    if path not in _loaded:
        d = np.load(path)
        _loaded[path] = tuple(np.ascontiguousarray(d[k], dtype=np.float32) for k in ("w0", "b0", "w1", "b1", "wp", "bp"))
    return _loaded[path]


def policy(weights, x):
    """weights: one MLP's (load()), or a list of them, whose probabilities are averaged."""
    if isinstance(weights, list):
        p = np.mean([policy(w, x) for w in weights], 0)
        return (p / p.sum()).astype(np.float32)
    w0, b0, w1, b1, wp, bp = weights
    h = np.maximum(x @ w0 + b0, 0)
    h = np.maximum(h @ w1 + b1, 0)
    z = h @ wp + bp
    p = np.exp(z - z.max())
    return (p / p.sum()).astype(np.float32)


def blend(p_net, p_mlp, k):
    """The root's priors at strength k (20 Nov, Tiago: how much the search must confirm before leaving the prior):
    up to 1, p_net^(1-k) p_mlp^k (k 0 the net's, 1 the MLP's); above 1, p_mlp^k, the MLP's sharpened (extending
    the blend past 1 would push away from the net instead). Normalised; floors at 1e-6 keep every move reachable."""
    a, m = np.maximum(np.asarray(p_net, np.float64), 1e-6), np.maximum(np.asarray(p_mlp, np.float64), 1e-6)
    q = np.exp((1 - k) * np.log(a) + k * np.log(m)) if k <= 1 else m ** k
    return (q / q.sum()).astype(np.float32)


def export(pt, out):
    """fovea_train.py's .pt (hidden 256-128, parts coarse+heads) -> the .npz load() reads."""
    import torch
    d = torch.load(pt, map_location="cpu")
    assert list(d["hidden"]) == [256, 128] and list(d["parts"]) == ["coarse", "heads"], (d["hidden"], d["parts"])
    n, p = d["net"], d["pol"]
    np.savez(out, w0=n["0.weight"].numpy().T, b0=n["0.bias"].numpy(), w1=n["2.weight"].numpy().T,
             b1=n["2.bias"].numpy(), wp=p["weight"].numpy().T, bp=p["bias"].numpy())


WINDOW = 3 * CROP * CROP + 1


def search_args(weights, board, heads, heading, alive, i):
    """What optimized.nb_fovea_prior needs for a search rooted here (rider i): the weights, each cell's exterior block
    in the root's frame, 1 / cells per block, the root's exterior (rounded as in training, in float32 as the search
    rounds it) and the first layer's sums at the root (bias + exterior)."""
    w0, b0, w1, b1, wp, bp = weights
    place = frame_of(int(heads[i, 0]), int(heads[i, 1]), int(heading[i]))[0]
    cellband = BAND_IDX[place].astype(np.int32)
    inv = (1.0 / BAND_COUNT).astype(np.float32)
    filled = cellband[board.ravel() != 0]
    cnt = np.bincount(filled[filled >= 0], minlength=len(BAND_COUNT)).astype(np.float32)
    coarse = (np.rint(cnt * inv * np.float32(255)) / np.float32(255)).astype(np.float32)
    h_root = (b0 + coarse @ w0[WINDOW:WINDOW + len(coarse)]).astype(np.float32)
    return (w0, b0, w1, b1, wp, bp, cellband, inv, coarse, h_root)
