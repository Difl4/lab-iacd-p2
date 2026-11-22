"""Score nets on the held-out reference set (refset.py): how often each net's own first choice (no search), among the
legal moves, is the reference search's move. Positions where the two reference searches disagree are dropped (the
target itself is a coin flip there); their count is reported. Paired differences against the first net listed, with
95% intervals clustered by game.

    python score_nets.py REFSET_DIR NAME=PATH ...      (PATH: a window net .npz, or a whole-board run dir with model.pt)
"""
import glob, json, os, sys
from pathlib import Path

import numpy as np

from agents.mcts.standard import load_net
from tron.optimized.batch import TRAILS

N = 128
DR = np.array([-1, 0, 1, 0])
DC = np.array([0, 1, 0, -1])
TURN = np.array([0, -1, 1])


def window_scores(net, window, alive_count):
    crop, (w0, b0, w1, b1, wp, bp, wv, bv) = net
    lo = (window.shape[-1] - crop) // 2
    x = np.concatenate([window[:, :, lo:lo + crop, lo:lo + crop].reshape(len(window), -1).astype(np.float32),
                        (alive_count / 17.0).astype(np.float32)[:, None]], axis=1)
    z = np.maximum(0, np.maximum(0, x @ w0 + b0) @ w1 + b1)
    return z @ wp + bp


def board_features(board, heads, heading, alive, i):
    """The whole-board net's features (experiments/2026-11-10-whole-board-net/train.py, Games.features with no
    drift and no mirror) from a position."""
    r0, c0 = heads[i]
    h0 = int(heading[i])
    right = (h0 + 1) % 4

    def place(r, c):
        dr = (r - r0 + N // 2) % N - N // 2
        dc = (c - c0 + N // 2) % N - N // 2
        f = dr * DR[h0] + dc * DC[h0]
        s = dr * DR[right] + dc * DC[right]
        return ((N // 2 - f) % N) * N + (N // 2 + s) % N

    cells = np.flatnonzero(board.ravel())
    out = [place(cells // N, cells % N), np.array([N * N + place(r0, c0)])]
    others = [j for j in np.flatnonzero(alive) if j != i]
    if others:
        oh = heads[others]
        out.append(2 * N * N + place(oh[:, 0], oh[:, 1]))
        nxt = []
        for j, (r, c) in zip(others, oh):
            for m in range(3):
                h = (int(heading[j]) + TURN[m]) % 4
                rr, cc = (r + DR[h]) % N, (c + DC[h]) % N
                if board[rr, cc] == 0:
                    nxt.append((rr, cc))
        if nxt:
            nx = np.array(nxt)
            out.append(3 * N * N + place(nx[:, 0], nx[:, 1]))
    return np.concatenate(out).astype(np.int64)


def board_scorer(run):
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent / "wbcode"))
    import train as T
    args = json.load(open(Path(run) / "result.json"))["args"]
    T.RADIUS, T.FAR_WEIGHT, T.NORM = args.get("radius", 0), args.get("far_weight", 1.0), args.get("norm", False)
    model = T.Net(args.get("hidden", 256), args.get("act", "relu"))
    model.load_state_dict(torch.load(Path(run) / "model.pt", map_location="cpu"), strict=False)
    model.eval()

    def score(p):
        out = []
        for k in range(len(p["turn"])):
            f = board_features(p["board"][k], p["heads"][k], p["heading"][k], p["alive"][k], int(p["rider"][k]))
            if T.RADIUS:
                cell = f % (N * N)
                f = f[(np.abs(cell // N - N // 2) <= T.RADIUS) & (np.abs(cell % N - N // 2) <= T.RADIUS)]
            with torch.no_grad():
                logits, _ = model(torch.as_tensor(f), torch.tensor([0]), torch.as_tensor(T.weights(f)))
            out.append(logits[0].numpy())
        return np.array(out)
    return score


def main():
    half = os.environ.get("REF_HALF")             # "A" (games 0, 2, ...: choosing a checkpoint) or "B" (reporting)
    files = sorted(f for f in glob.glob(sys.argv[1] + "/*.npz") if not f.endswith(".tmp.npz"))
    if half:
        files = files[0 if half == "A" else 1::2]
    keys = ("turn", "rider", "set", "board", "heads", "heading", "alive", "window", "alive_count", "reference",
            "refs_agree", "replayed")
    parts = [{k: np.load(f)[k] for k in keys} for f in files]
    p = {k: np.concatenate([q[k] for q in parts]) for k in keys}
    game = np.concatenate([np.full(len(q["turn"]), n) for n, q in enumerate(parts)])
    w = p["window"]
    c = w.shape[-1] // 2
    legal = np.stack([w[:, TRAILS, c - 1, c] == 0, w[:, TRAILS, c, c - 1] == 0, w[:, TRAILS, c, c + 1] == 0], axis=1)
    hits = {}
    for spec in sys.argv[2:]:
        name, path = spec.split("=", 1)
        logits = window_scores(load_net(path), w, p["alive_count"]) if path.endswith(".npz") else board_scorer(path)(p)
        hits[name] = np.where(legal, logits, -1e9).argmax(1) == p["reference"]
    ok = p["refs_agree"]
    print(f"{len(files)} games, {len(ok)} positions; replay exact {p['replayed'].mean():.3f}; the two references "
          f"agree on {ok.mean():.3f} (only those scored)")
    base = next(iter(hits))
    for s in ("hard", "random"):
        m = ok & (p["set"] == s)
        print(f"\n{s}: {m.sum()} positions")
        for name, h in hits.items():
            line = f"  {name:22s} {h[m].mean():.3f}"
            if name != base:
                d = h[m].astype(float) - hits[base][m]
                g = game[m]
                ids = np.unique(g)
                rng = np.random.default_rng(0)
                sums = np.array([d[g == x].sum() for x in ids]); cnt = np.array([(g == x).sum() for x in ids])
                boot = [sums[b].sum() / cnt[b].sum() for b in (rng.integers(0, len(ids), len(ids)) for _ in range(2000))]
                line += f"   vs {base}: {d.mean():+.3f} [{np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}]"
            print(line)


if __name__ == "__main__":
    main()
