"""What the foveated MLP sees and how it moves the search, turn by turn in a real game: for one seat of ours, at
every turn it searched (alive, not yet sealed off), the MLP's inputs, net1's and the MLP's move probabilities, the
root prior the submitted agent blends from them (agents/mcts/sharp.py: k_at(turn, K_OPEN, K_LATE)), and the search
run twice from that position, recorded cell by cell (experiments/2026-11-12-opponent-model/search_record.py's
search_recorded, the agent's compiled search plus a count of the cells each rider entered):

  with the MLP   the root's priors = the blend (what the submitted agent does)
  net1 only      the root's priors = net1's (main before this experiment)

Both searches: ITERATIONS iterations in one tree, the same seed, the agent's opponent model (main's table, counted per
opponent from the game so far). The game itself was played with 8 workers on one tree; the replay uses one tree so
the two searches differ only in the root's priors.

    python mlp_record.py SOURCE SEED [--seat N] [--iterations 3000]      # -> results/mlp_SEED.json + .npz
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "experiments" / "2026-11-12-opponent-model")]
_env = dict(os.environ)
import search_record as SR  # noqa: E402  (it sets its own sessions' MCTS_* at import; put back below)
os.environ.clear()
os.environ.update({k: v for k, v in _env.items() if not k.startswith("MCTS_")})

from agents.mcts import fovea_root, sharp  # noqa: E402
from agents.mcts import play  # noqa: E402
from agents.mcts.optimized import nb_net_input, nb_net_policy  # noqa: E402
from tron import archive  # noqa: E402
from tron.optimized.fill import nb_isolated  # noqa: E402
from tron.optimized.rules import nb_step  # noqa: E402

ENTRY = "MCTS_NET"


def nearest(heads, heading, alive, order, i=0):
    """The seats in the MLP's head slots (fovea_root.exterior_and_heads' order), nearest first."""
    _, f, s = fovea_root.frame_of(int(heads[i, 0]), int(heads[i, 1]), int(heading[i]))
    others = [j for j in np.flatnonzero(alive) if j != i]
    if not others:
        return []
    cells = heads[others, 0] * fovea_root.N + heads[others, 1]
    dist = np.abs(f[cells]) + np.abs(s[cells])
    return [int(order[others[k]]) for k in np.argsort(dist, kind="stable")[:fovea_root.K]]


def search(b, hs, hd, al, how, prev, prior, forest, counts, iterations):
    """One recorded search from this root with these root priors: (move, root visits, own layer, opponents' layer)."""
    play.clear_forest(forest, play._seed(hs, b))
    tree = tuple(a[0] for a in forest)
    tree[5][0, :] = prior
    weights, crop, puct, radius = play.net(ENTRY)
    counts[:len(hs)] = 0
    SR.search_recorded(tree, b, hs, hd, al, 0, iterations, weights, crop, puct, radius, how, prev, counts[:len(hs)])
    child, visits = tree[0], tree[1]
    root = [int(visits[child[0, a]]) if child[0, a] >= 0 else 0 for a in range(3)]
    return int(play.best_move(forest)), root, SR.levels(counts[0]), SR.levels(counts[1:len(hs)].sum(0))


def record_game(row, seat, iterations):
    SR.ITERATIONS = iterations                       # levels() scales by it
    g = archive.load(row["id"])
    n = g["size"]
    starts, moves = np.asarray(g["starts"]), np.asarray(g["moves"], np.int32)
    owner = np.zeros((n, n), np.int16)
    heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = np.ascontiguousarray(starts[:, 2], np.int8)
    for i, (r, c) in enumerate(heads):
        owner[r, c] = i + 1
    alive = np.ones(len(heads), np.bool_)
    death = np.full(len(heads), -1, np.int32)
    play._seats.clear()
    play._field.clear()
    forest = play.new_forest(1, play.CAPACITY, 0)
    counts = np.zeros((len(heads), n * n), np.int32)
    mlp = sharp.weights()
    with_net = play.net(ENTRY)
    out, turn = [], 0
    while turn < len(moves) and alive.sum() > 1 and alive[seat]:
        taken = np.ascontiguousarray(owner != 0, np.uint8)
        if nb_isolated(taken, heads, alive, seat):
            break
        b, hs, hd, al, order = SR.view(owner, heads, heading, alive, seat)
        how, prev = play.opponents_model(b, hs, hd, play.straight(ENTRY), play.count(ENTRY), ENTRY,
                                         play.carry(ENTRY), play.prev_known(ENTRY))
        p_net = nb_net_policy(with_net[0], nb_net_input(b, hs, hd, al, 0, with_net[1]))
        coarse, _ = fovea_root.exterior_and_heads(b, hs, hd, al, 0)
        p_mlp = fovea_root.policy(mlp, fovea_root.inputs(b, hs, hd, al, 0, nb_net_input(b, hs, hd, al, 0, fovea_root.CROP)))
        k = sharp.k_at(turn, sharp.K_OPEN, sharp.K_LATE)
        prior = fovea_root.blend(p_net, p_mlp, k)
        a = search(b, hs, hd, al, how, prev, prior, forest, counts, iterations)
        z = search(b, hs, hd, al, how, prev, p_net, forest, counts, iterations)
        out.append(dict(turn=turn, k=round(float(k), 3), p_net=[round(float(x), 4) for x in p_net],
                        p_mlp=[round(float(x), 4) for x in p_mlp], prior=[round(float(x), 4) for x in prior],
                        coarse=np.rint(coarse * 255).astype(int).tolist(), heads=nearest(hs, hd, al, order),
                        played=int(moves[turn][seat]), mlp=dict(move=a[0], root=a[1], own=a[2], opp=a[3]),
                        net1=dict(move=z[0], root=z[1], own=z[2], opp=z[3])))
        turn = nb_step(taken, heads, heading, alive, death, turn, moves[turn])
        for i in np.flatnonzero(alive):
            owner[heads[i, 0], heads[i, 1]] = i + 1
        if turn % 50 == 0:
            print(f"  turn {turn}", flush=True)
    keys = sorted({(dr // fovea_root.BLOCK) * 1000 + dc // fovea_root.BLOCK
                   for dr in range(-64, 64) for dc in range(-64, 64)
                   if fovea_root.LO <= max(abs(dr), abs(dc)) <= fovea_root.HI})
    return dict(seed=row["seed"], source=row["source"], size=n, seat=seat, seats=row["seats"], ranks=row["ranks"],
                starts=starts.tolist(), moves=moves.tolist(), turns=out, iterations=iterations, levels=SR.LEVELS,
                min_share=SR.MIN_SHARE, band_keys=keys, window=fovea_root.CROP, k_heads=fovea_root.K,
                lo=fovea_root.LO, hi=fovea_root.HI, block=fovea_root.BLOCK)


def pack(rec):
    """The four layers of every turn (with the MLP: own, opponents; net1 only: own, opponents) as search_record.pack's
    stream; index rows (turn, layer 0-3, offset, length); `coarse` (turn, block) the MLP's exterior, 0-255."""
    stream, index = [], []
    for t, here in enumerate(rec["turns"]):
        for layer, cells in enumerate((here["mlp"].pop("own"), here["mlp"].pop("opp"),
                                       here["net1"].pop("own"), here["net1"].pop("opp"))):
            start = len(stream)
            by = {}
            for c, lv in cells:
                by.setdefault(lv, []).append(c)
            for lv in sorted(by):
                cs = sorted(by[lv])
                stream += [lv, len(cs), cs[0]] + [y - x for x, y in zip(cs, cs[1:])]
            index.append([t, layer, start, len(stream) - start])
    coarse = np.array([here.pop("coarse") for here in rec["turns"]], np.uint8).reshape(len(rec["turns"]), -1)
    return rec, dict(stream=np.asarray(stream, np.uint16), index=np.asarray(index, np.int32), coarse=coarse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("seed", type=int)
    ap.add_argument("--seat", type=int, help="default: the best-placed seat of the submitted agent")
    ap.add_argument("--iterations", type=int, default=3000)
    a = ap.parse_args()
    row = archive.query(source=a.source, seed=a.seed)[0]
    seat = a.seat
    if seat is None:
        ours = [i for i, s in enumerate(row["seats"]) if s == "agent:play_s15_05_shared"]
        seat = min(ours, key=lambda i: row["ranks"][i])
    rec, arrays = pack(record_game(row, seat, a.iterations))
    base = HERE / "results" / f"mlp_{a.seed}"
    base.parent.mkdir(exist_ok=True)
    base.with_suffix(".json").write_text(json.dumps(rec, separators=(",", ":")))
    np.savez_compressed(base.with_suffix(".npz"), **arrays)
    same = sum(t["mlp"]["move"] == t["played"] for t in rec["turns"])
    print(f"seed {a.seed} seat {seat}: {len(rec['turns'])} turns; with the MLP the replay chose the game's move "
          f"{same} times; the two searches differ in {sum(t['mlp']['move'] != t['net1']['move'] for t in rec['turns'])}")


if __name__ == "__main__":
    main()
