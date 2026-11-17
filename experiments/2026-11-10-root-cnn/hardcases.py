"""The root CNN on the hard cases, against territory on the same positions.

    python hardcases.py MODEL.pt [EVAL.json]

1. The mistake finder's confirmed escapes (robust labels, gens 1-2; all 40 games are in the CNN's test split): at the
   decisive position, our space after each of our three moves (our head moved, nothing else, as
   ../2026-11-10-root-veto/veto.py), scored by the CNN's forecast of our cells at each horizon, by today's territory
   (our Voronoi cells after the move), by the cells we could still reach and, for a net with a cut head, by the
   cells kept: territory after the move less the cells the head expects lost by each cut horizon (never the raw
   lost sum, which rewards a move that shrinks the territory). Counted: positions where the predictor ranks the
   strong player's escape strictly above the move our agent played, and the screen for a net that guides a search
   rather than picking the move: positions where the escape is kept among the top two of the three moves.
2. Deaths within 30 turns, from the test predictions (EVAL.json, train.py's): among riders alive at t, those dead (or
   left with no cell) 30 turns later; AUC of the forecast (predicted cells at 30, and that over the cells now) against
   the cells now and their 10-turn trend, with a bootstrap over games.
"""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(HERE.parent / "2026-11-08-board-variants"), str(HERE)]
import train as T  # noqa: E402
from leafbench import voronoi  # noqa: E402
from tron import archive  # noqa: E402
from tron.encoding import DC, DR, TURN  # noqa: E402
from tron.optimized.fill import nb_region  # noqa: E402
from tron.optimized.rules import nb_step  # noqa: E402

N = 128
MOVES = ("forward", "left", "right")


def replay(starts, moves, stop):
    """Board, who laid each cell (-1 free), heads, heading, alive after `stop` turns."""
    board = np.zeros((N, N), np.uint8)
    who = np.full((N, N), -1, np.int8)
    heads = np.ascontiguousarray(starts[:, :2], np.int32)
    heading = np.ascontiguousarray(starts[:, 2], np.int8)
    board[heads[:, 0], heads[:, 1]] = 1
    for i, (r, c) in enumerate(heads):
        who[r, c] = i
    alive = np.ones(len(heads), np.bool_)
    death = np.full(len(heads), -1, np.int32)
    turn = 0
    while turn < stop and alive.sum() > 1:
        was = alive.copy()
        turn = nb_step(board, heads, heading, alive, death, turn, np.asarray(moves[turn], np.int32))
        for i in np.flatnonzero(was):
            if who[heads[i, 0], heads[i, 1]] < 0:
                who[heads[i, 0], heads[i, 1]] = i
    return board, who, heads, heading, alive


def expected_lost(cut_logits, owner, riders):
    """Cells of each rider's territory its cut head expects lost by each cut horizon, (riders, len(T.CUT_K)):
    the lost channel (every other one, the line channels between) through a sigmoid, summed over its cells."""
    p = 1 / (1 + np.exp(-np.asarray(cut_logits, np.float64)[:, 0::2]))             # (riders, len(CUT_K), r, r)
    own = np.stack([owner == i for i in range(riders)])[:, None]
    return (p * own).sum((-2, -1))


def in_top_two(scores, escape):
    """The screen: the escape is not the one move a search guided by these scores would prune — at most one of the
    other moves scores strictly above it."""
    return sum(s > scores[escape] for s in scores) <= 1


def forecast(model, positions):
    """Predicted cells per rider and horizon, (len(positions), R, len(T.HORIZONS)), and the cut head's expected lost
    cells, (len(positions), R, len(T.CUT_K)), or None for a net without one."""
    out, lost = [], []
    with torch.no_grad():
        for k in range(0, len(positions), 8):
            batch = []
            for board, who, heads, heading, alive in positions[k:k + 8]:
                owner = voronoi(board, heads, alive)[0].astype(np.int8)
                batch.append(dict(owner=owner, trail=who, heads=heads.astype(np.int64), heading=heading.astype(np.int64),
                                  alive=alive, target=np.zeros((len(T.HORIZONS), N, N), np.int8)))
            x, xn, base, _, alive = T.batch_tensors(batch, 128)
            p = torch.softmax(model(*(t.to(T.DEVICE) for t in (x, xn, base, alive))), 1).cpu()
            out.append(p[:, :-1].sum((-2, -1)).numpy())
            if model.cut is not None:
                cut = model.cut.cpu().numpy()
                lost.extend(expected_lost(cut[b], batch[b]["owner"], cut.shape[1]) for b in range(len(batch)))
    return np.concatenate(out), (np.stack(lost) if lost else None)


def escapes(model):
    rows = []
    for f in ("robust_gen1.jsonl.gz", "robust_gen2.jsonl.gz"):
        for e in map(json.loads, gzip.open(HERE.parent / "2026-11-08-mistake-finder" / "results" / f, "rt")):
            if e.get("tag") != "robust":
                continue
            source = "loop/gen_001" if e["seed"] < 2_000_000 else "loop/gen_002"
            g = archive.load(next(r for r in archive.query(source=source) if r["seed"] == e["seed"])["id"])
            board, who, heads, heading, alive = replay(g["starts"], g["moves"], e["mistake_turn"])
            me = e["rider"]
            after, scores = [], {"territory": [], "reach": []}
            for m in range(3):
                h = (heading[me] + TURN[m]) % 4
                r, c = (heads[me, 0] + DR[h]) % N, (heads[me, 1] + DC[h]) % N
                if board[r, c]:
                    scores["territory"].append(-1)
                    scores["reach"].append(-1)
                    after.append(None)
                    continue
                b2, w2, h2, d2 = board.copy(), who.copy(), heads.copy(), heading.copy()
                b2[r, c], w2[r, c], h2[me], d2[me] = 1, me, (r, c), h
                scores["territory"].append(int((voronoi(b2, h2, alive)[0] == me).sum()))
                scores["reach"].append(int(nb_region(b2, r, c).sum()))
                after.append((b2, w2, h2, d2, alive))
            legal = [m for m in range(3) if after[m] is not None]
            pred, lost = forecast(model, [after[m] for m in legal])
            for k, hz in enumerate(T.HORIZONS):
                s = [-1.0] * 3
                for j, m in enumerate(legal):
                    s[m] = float(pred[j, me, k])
                scores[f"forecast {hz}"] = s
            if lost is not None:
                for k, hz in enumerate(T.CUT_K):
                    s = [-1.0] * 3
                    for j, m in enumerate(legal):
                        s[m] = scores["territory"][m] - float(lost[j, me, k])
                    scores[f"kept {hz}"] = s
            rows.append(dict(seed=e["seed"], turn=e["mistake_turn"], played=e["played"], escape=e["label"], scores=scores))
    return rows


def auc(y, s, rng=None):
    """P(score of a positive > score of a negative), ties 0.5."""
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    while i < len(ss):                                      # average ranks over ties
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    pos = y.sum()
    return (ranks[y].sum() - pos * (pos + 1) / 2) / (pos * (len(y) - pos))


def deaths(eval_path):
    d = json.load(open(eval_path))
    k30 = list(d["horizons"]).index("30")
    games, y, risk = [], [], {"forecast 30": [], "forecast 30 / cells now": [], "cells now": [], "trend": []}
    for r in d["rows"]:
        if "30" not in r["later"]:
            continue
        mass, cells, prev, later = np.array(r["mass"]), np.array(r["cells"]), np.array(r["prev"]), np.array(r["later"]["30"])
        for i in np.flatnonzero(r["alive"]):
            games.append(r["seed"])
            y.append(later[i] == 0)
            risk["forecast 30"].append(-mass[i, k30])
            risk["forecast 30 / cells now"].append(-mass[i, k30] / max(cells[i], 1))
            risk["cells now"].append(-cells[i])
            risk["trend"].append(-cells[i] / max(prev[i], 1))
    y, games = np.array(y), np.array(games)
    risk = {k: np.array(v, float) for k, v in risk.items()}
    ids = np.unique(games)
    by = {g: np.flatnonzero(games == g) for g in ids}
    rng = np.random.default_rng(0)
    base = {k: auc(y, v) for k, v in risk.items()}
    boots = {k: [] for k in risk}
    for _ in range(300):
        idx = np.concatenate([by[g] for g in rng.choice(ids, len(ids))])
        a_cells = auc(y[idx], risk["cells now"][idx])
        for k, v in risk.items():
            boots[k].append(auc(y[idx], v[idx]) - a_cells)
    return len(y), int(y.sum()), len(ids), base, {k: np.percentile(v, [2.5, 97.5]) for k, v in boots.items()}


def main():
    model_path, eval_path = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None
    T.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(model_path, map_location=T.DEVICE)
    T.heads_of(state)
    model = T.Forecast(128, 32).to(T.DEVICE)
    model.load_state_dict(state)
    model.eval()
    rows = escapes(model)
    three = sum(all(v >= 0 for v in r["scores"]["territory"]) for r in rows)
    print(f"1. confirmed escapes: {len(rows)} positions ({three} with three legal moves); the predictor ranks the "
          f"escape strictly above the played move in / keeps it in the top two in:")
    for name in rows[0]["scores"]:
        above = sum(r["scores"][name][r["escape"]] > r["scores"][name][r["played"]] for r in rows)
        tie = sum(r["scores"][name][r["escape"]] == r["scores"][name][r["played"]] for r in rows)
        kept = sum(in_top_two(r["scores"][name], r["escape"]) for r in rows)
        print(f"   {name:14s} above {above:2d} of {len(rows)} (ties {tie})   top two {kept:2d} of {len(rows)}")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"hardcases_{Path(model_path).parent.name}.json").write_text(json.dumps(rows, indent=1))
    if eval_path is None:
        return
    n, dead, ng, base, ci = deaths(eval_path)
    print(f"2. dead (or no cell left) within 30 turns: {dead} of {n} rider-positions, {ng} test games; AUC "
          f"(difference to cells now, 95% bootstrap over games):")
    for k in base:
        print(f"   {k:24s} {base[k]:.3f}  ({ci[k][0]:+.3f}, {ci[k][1]:+.3f})")


if __name__ == "__main__":
    main()
