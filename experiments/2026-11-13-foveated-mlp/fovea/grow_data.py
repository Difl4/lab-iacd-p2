"""Inputs for the ring-growth net (13 Nov): for every sample of the given games, the board in the rider's frame (forward up,
head at the centre) as 16,384 packed bits, the 8 nearest heads (fovea.py's 64 values) and the alive count, plus the
labels (visits, q, value, kind, iterations, turn, rider, the shard index). One file per game.

    python grow_data.py OUT_DIR SHARDS...
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fovea as F  # noqa: E402

N = 128


def one(path, out):
    from tron.encoding import from_game
    from tron.engine import TronGame
    from tron.optimized.rules import nb_step
    dst = os.path.join(out, os.path.basename(path))
    if os.path.exists(dst):
        return
    d = np.load(path)
    moves = d["moves"].astype(np.int32)
    board, heads, heading, alive, death = from_game(TronGame(n_riders=moves.shape[1], size=N, seed=int(d["seed"])))
    board |= d["obstacles"]
    turns, riders = d["turn"], d["rider"]
    bits = np.zeros((len(turns), N * N // 8), np.uint8)
    hd = np.zeros((len(turns), F.HEADS), np.float16)
    order = np.argsort(turns, kind="stable")
    t = k = 0
    while k < len(order):
        while t < turns[order[k]]:
            t = nb_step(board, heads, heading, alive, death, t, moves[t])
        while k < len(order) and turns[order[k]] == t:
            j = order[k]
            i = int(riders[j])
            place, _, _ = F.frame_of(int(heads[i, 0]), int(heads[i, 1]), int(heading[i]))
            fr = np.zeros(N * N, np.uint8)
            fr[place] = board.ravel() != 0
            bits[j] = np.packbits(fr)
            hd[j] = F.features(board, heads, heading, alive, i)[1]
            k += 1
    tmp = dst[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, bits=bits, heads=hd, alive_count=d["alive_count"], visits=d["visits"], q=d["q"],
                        value=d["value"], kind=d["kind"], iterations=d["iterations"], turn=turns, rider=riders)
    os.replace(tmp, dst)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "2"))) as pool:
        list(pool.map(one, sys.argv[2:], [out] * len(sys.argv[2:])))
    print(f"{len(sys.argv) - 2} games", flush=True)
