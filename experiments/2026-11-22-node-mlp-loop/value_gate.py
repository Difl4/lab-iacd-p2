"""The offline gate for a learned leaf (22 Nov, Tiago: switch the leaf from territory to the learned value only once it
surpasses territory). On held-out games' labelled positions (shards: each root move's visits and value from the
teacher's search), the value head of a fovea_train.py model against territory (optimized.nb_leaf_value, the leaf the
search uses), two ways:

  root    how well each predicts the search's value of the position (fovea_train.search_value): correlation over
          positions (territory's scale is not the search's; a leaf only has to order positions);
  moves   what a leaf is for: after each root move the search explored (>= MIN_VISITS), the position one turn on
          (the other riders' moves as in the game), scored by each; the share of move pairs whose search values
          differ by more than GAP that each orders as the search does. Paired by position, bootstrap 95% interval.

Only full searches (kind 2, >= 800 iterations): the base games also hold the weak riders' 25-400, whose values are
little more than territory. With all of the held-out games' positions, GAP 0.08 and MIN_VISITS 50 (the loop's
settings) leave ~3,300 positions with pairs clear of the search's own noise (~0.06 sd at 50-500 visits); at 0.02
most pairs are noise and both leaves sit near a coin flip.

  within  the root correlation inside stretches of WINDOW turns of one game: positions that can meet in one search
          (the leaves of one search are a few turns from its root); the game's phase, which never varies inside a
          search, is taken out.

PASS (the learned leaf goes on to games, which decide; 23 Nov, Tiago): move ordering ahead of territory (interval
above 0) and a root correlation of at least MIN_ROOT. Not "ahead of territory on both" (22 Nov): the reference is
the search built on territory, so its root correlation (0.92) is territory agreeing with itself, and a leaf can only
reach it by being territory (a hybrid starting as territory lost it with every correction, 23 Nov); MIN_ROOT keeps
the calibration a search needs to compare positions.
First readings (22 Nov, 340 base games, 20 held out, full searches): root correlation learned 0.63 vs territory
0.92; move ordering -0.054 [-0.077, -0.030], and with children.py's rows -0.012 [-0.036, +0.012]. Not passed.

    python value_gate.py MODEL.pt SHARD... [--positions 200000 --gap 0.08 --min-visits 50]
"""
import argparse
import ast
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "experiments" / "2026-11-13-foveated-mlp" / "fovea")]
from agents.mcts import fovea_root  # noqa: E402
from agents.mcts.optimized import nb_leaf_value, nb_net_input  # noqa: E402
from tron.optimized.rules import nb_step  # noqa: E402
from varied_shards import start  # noqa: E402

MIN_VISITS, GAP = 30, 0.02
MIN_ROOT, WINDOW = 0.80, 50


def _search_value():
    src = (REPO / "experiments/2026-11-13-foveated-mlp/fovea/fovea_train.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "search_value")
    ns = {"np": np}
    exec(compile(ast.Module([fn], []), "fovea_train.py", "exec"), ns)
    return ns["search_value"]


search_value = _search_value()


class Value:
    """A fovea_train.py model's value head on play-time inputs (fovea_root.inputs)."""

    def __init__(self, pt):
        d = torch.load(pt, map_location="cpu")
        layers, width = [], 3 * fovea_root.CROP ** 2 + 1 + len(fovea_root.BAND_COUNT) + 8 * fovea_root.K
        for h in d["hidden"]:
            layers += [torch.nn.Linear(width, h), torch.nn.ReLU()]
            width = h
        self.net = torch.nn.Sequential(*layers)
        self.net.load_state_dict(d["net"])
        self.vh = torch.nn.Linear(width, 1)
        self.vh.load_state_dict(d["vh"])
        self.hybrid = d.get("hybrid")          # rank_train.py --hybrid: a territory logit + b + the net's correction

    @torch.no_grad()
    def logit(self, x, territory):
        """The leaf's logit for input rows x and their territory values."""
        z = self.vh(self.net(torch.as_tensor(x))).squeeze(-1).double()
        if self.hybrid:
            p = torch.as_tensor(territory, dtype=torch.float64).clamp(1e-4, 1 - 1e-4)
            z = z + self.hybrid["a"] * torch.log(p / (1 - p)) + self.hybrid["b"]
        return z

    def __call__(self, board, heads, heading, alive, i, territory):
        x = fovea_root.inputs(board, heads, heading, alive, i, nb_net_input(board, heads, heading, alive, i, fovea_root.CROP))
        return float(torch.sigmoid(self.logit(x[None], [territory]))[0])


def positions(shard, value, budget):
    """(learned root, territory root, search root, [(q, learned child, territory child)]) per usable position."""
    d = np.load(shard)
    moves = d["moves"].astype(np.int32)
    riders = moves.shape[1]
    starts = (np.column_stack([d["start_heads"], d["start_heading"]]).astype(np.int32) if "start_heads" in d.files
              else None)                                              # the loop's own games: the engine's seeded start
    board, heads, heading, alive, death = start(starts, int(d["seed"]), riders)
    if "obstacles" in d.files:
        board |= d["obstacles"].astype(board.dtype)
    want = {}
    full = (d["kind"] == 2) & (d["iterations"] >= 800)       # full searches only (the base games also hold the
    for k, (t, i) in enumerate(zip(d["turn"], d["rider"])):   # weak riders' 25-400: their values are territory's)
        if full[k] and (d["visits"][k] >= MIN_VISITS).sum() >= 2:
            want.setdefault(int(t), []).append(k)
    out, t = [], 0
    while t < len(moves) and alive.sum() >= 2 and len(out) < budget:
        for k in want.get(t, []):
            i = int(d["rider"][k])
            n0 = int(alive.sum())
            kids = []
            for a in range(3):
                if d["visits"][k][a] < MIN_VISITS:
                    continue
                b, h, g, al, de = board.copy(), heads.copy(), heading.copy(), alive.copy(), death.copy()
                mv = moves[t].copy()
                mv[i] = a
                nb_step(b, h, g, al, de, t, mv)
                if not al[i]:
                    continue                                          # dead on the spot: no leaf to score
                terr = float(nb_leaf_value(b, h, al, al, i, n0))
                kids.append((float(d["q"][k][a]), value(b, h, g, al, i, terr), terr))
            out.append((value(board, heads, heading, alive, i, float(d["territory"][k])), float(d["territory"][k]),
                        float(search_value(d["visits"][k][None], d["q"][k][None])[0]), kids, t))
        t = nb_step(board, heads, heading, alive, death, t, moves[t])
    return out


def agreement(kids, which):
    """Share of the move pairs (search values apart by more than GAP) this leaf orders as the search does."""
    pairs = [(x, y) for n, x in enumerate(kids) for y in kids[n + 1:] if abs(x[0] - y[0]) > GAP]
    if not pairs:
        return None
    return float(np.mean([(x[which] - y[which]) * (x[0] - y[0]) > 0 for x, y in pairs]))


def within(x, y, groups):
    """Correlation of x and y after each group's mean is taken out of both."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    _, g = np.unique(groups, axis=0, return_inverse=True)
    g = g.ravel()
    n = np.bincount(g)
    xd = x - (np.bincount(g, x) / n)[g]
    yd = y - (np.bincount(g, y) / n)[g]
    return float((xd * yd).sum() / np.sqrt((xd * xd).sum() * (yd * yd).sum()))


def passes(root_learned, lo):
    return root_learned >= MIN_ROOT and lo > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--positions", type=int, default=600)
    ap.add_argument("--gap", type=float, default=0.02, help="move pairs whose search values differ by more than this")
    ap.add_argument("--min-visits", type=int, default=30, help="moves the search explored at least this much")
    a = ap.parse_args()
    global GAP, MIN_VISITS
    GAP, MIN_VISITS = a.gap, a.min_visits
    value = Value(a.model)
    per = max(1, a.positions // len(a.shards))
    rows, groups = [], []
    for n, s in enumerate(a.shards):
        for r in positions(s, value, per):
            rows.append(r)
            groups.append((n, r[4] // WINDOW))
    lr, tr, sr = (np.array([r[j] for r in rows]) for j in range(3))
    c_learned, c_terr = np.corrcoef(lr, sr)[0, 1], np.corrcoef(tr, sr)[0, 1]
    w_learned, w_terr = within(lr, sr, groups), within(tr, sr, groups)
    paired = [(agreement(r[3], 1), agreement(r[3], 2)) for r in rows]
    paired = [p for p in paired if p[0] is not None]
    diff = [x - y for x, y in paired]
    rng = random.Random(0)
    boot = sorted(np.mean([rng.choice(diff) for _ in diff]) for _ in range(2000)) if diff else [np.nan] * 2000
    lo, hi = boot[50], boot[1949]
    d = np.load(a.shards[0])
    b, h, g, al, _ = start(None, int(d["seed"]), d["moves"].shape[1])
    t0 = time.perf_counter()
    for _ in range(200):
        value(b, h, g, al, 0, 0.5)
    t_learned = (time.perf_counter() - t0) / 200 * 1e6
    print(f"{len(rows)} positions of {len(a.shards)} games; {len(diff)} with move pairs apart by > {GAP}")
    print(f"root: correlation with the search's value: learned {c_learned:.3f}, territory {c_terr:.3f}; within "
          f"{WINDOW}-turn stretches of a game: learned {w_learned:.3f}, territory {w_terr:.3f}")
    print(f"moves: pairs ordered as the search: learned {np.mean([x for x, _ in paired]):.3f}, territory "
          f"{np.mean([y for _, y in paired]):.3f}; learned - territory {np.mean(diff):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"learned value, NumPy+torch per call (not the compiled leaf): {t_learned:.0f} us")
    ok = passes(c_learned, lo)
    print("PASS: the learned leaf goes on to games" if ok else "NOT PASSED: territory stays the leaf")
    return ok


if __name__ == "__main__":
    main()
