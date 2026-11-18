"""Does the forecast see a rider's loss coming? The root CNN on the closings of held-out games, against territory.

    python cutgate.py GAMES_DIR MODEL.pt [MODEL.pt ...] [--every 20] [--limit N] [--out results/cutgate.json]

A case: a test game (seed % 10 == 0), a turn s, a rider and k = 10, 30 or 100 turns ahead, where by turn s + k the
rider has lost at least 20 cells of its territory (labels.cut: free, and out of its reach) and is left on the smaller
side (it can reach fewer cells than it was cut off from). "New" cases are those not yet a loss at the horizon before,
so the closing is at least that far ahead. On the cells of its territory at s that are still free at s + k:

- order: P(the forecast at horizon k gives a cell it keeps more than a cell it loses), ties 0.5. Territory gives
  every one of these cells to the rider, so 0.5; "distance" is P(a lost cell is more steps from the rider's head at
  s than a kept one): under 0.5 when the cells it loses are the nearer ones.
- seen: 1 - the mean forecast on the cells it loses (territory: 0); alarm: the same on the cells it keeps (which it
  can still reach, though a nearer rider may own them by then: not 0 for a perfect forecast).
- label head (nets trained with --cut-loss): order by the head's own lost output.

Means over cases, 95% bootstrap over games; with several models, each one's difference to the first, paired.

Warning: the same question one level up, over every rider, turn and horizon looked at (the rider alive at both
turns): will this be a case? How well each score ranks the cases above the rest (ties 0.5), 95% bootstrap over games:

- territory: a small share of the cells the rider can reach being its territory.
- race: it has a choke cell another rider can step onto first or at the same turn (labels.race; yes or no). A rule
  on the position, no net. It has no row among the cells above: the cells behind such a choke are never the
  rider's territory, another rider being nearer to all of them (0 of 1,238,312 such cells in 714 cases).
- a net: the share of its territory the forecast takes from it at that horizon (1 - the mean forecast on its cells).
  "cut head" (nets trained with --cut-loss): the cells of its territory the head expects it to lose, summed.
  Each net's difference to the race rule is printed: a net that cannot beat a rule on the position has not learnt it.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train as T  # noqa: E402
from labels import DC, DR, cut, race, reach  # noqa: E402

LEAST = 20            # cells of its territory lost for a case


@njit(cache=True)
def steps(board, head):
    """Steps from the head to each free cell it can reach (-1 elsewhere)."""
    n = board.shape[0]
    dist = np.full((n, n), -1, np.int32)
    q = np.empty(n * n, np.int64)
    q[0] = head[0] * n + head[1]
    dist[head[0], head[1]] = 0
    first, tail = 0, 1
    while first < tail:
        r, c = q[first] // n, q[first] % n
        first += 1
        for d in range(4):
            rr, cc = (r + DR[d]) % n, (c + DC[d]) % n
            if board[rr, cc] == 0 and dist[rr, cc] < 0:
                dist[rr, cc] = dist[r, c] + 1
                q[tail] = rr * n + cc
                tail += 1
    dist[head[0], head[1]] = -1
    return dist


def above(a, b):
    """P(a value of a > a value of b), ties 0.5; nan if either is empty."""
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    b = np.sort(b)
    less, upto = np.searchsorted(b, a, "left"), np.searchsorted(b, a, "right")
    return float((less + 0.5 * (upto - less)).mean() / len(b))


def contested(board, head, others):
    """Whether the rider has a choke cell that another rider (heads `others`) can step onto first or at the same
    turn."""
    choke, mine, theirs = race(board, head, others)
    return bool((choke & (theirs > 0) & (theirs <= mine)).any())


def ranking(score, y):
    """P(a case's score > another position's), ties 0.5 (the area under the ROC curve); nan without both kinds."""
    return above(score[y], score[~y])


def events(g, every=20, ks=T.CUT_K, least=LEAST):
    """The cases of one game: t, k, rider, the lost cells, the kept cells of its territory, whether it is new."""
    return (ev for *_, ev in looked(g, every, ks, least) if ev is not None)


def looked(g, every=20, ks=T.CUT_K, least=LEAST):
    """Every turn, horizon and rider the gate looks at (the rider alive at t): t, k, rider and its case,
    None when it is not one. A rider that dies before t + k is looked at on its last living turn."""
    vor, laid, heads, alive = g["vor"], g["laid"], g["heads"], g["alive"]
    last = heads.shape[0] - 1
    everything = np.ones(laid.shape, np.bool_)
    for t in range(0, last + 1, every):
        if alive[t].sum() < 2:
            break
        for i in np.flatnonzero(alive[t]):
            own = vor[t // 10] == i
            hs = heads[t, i].astype(np.int64)
            before = 0
            for k in ks:
                u = min(t + k, last)
                if not alive[u, i]:                                 # dead by then: as it stood on its last living turn
                    u = t + int(np.argmin(alive[t:u + 1, i])) - 1
                hu = heads[u, i].astype(np.int64)
                lost, _ = cut(laid, t, u, hs, hu, own)
                n = int(lost.sum())
                ev = None
                if n >= least:
                    kept = reach(((laid >= 0) & (laid <= u)).astype(np.uint8), hu)
                    if kept.sum() < cut(laid, t, u, hs, hu, everything)[0].sum():
                        ev = dict(t=t, k=k, rider=int(i), lost=lost, kept=kept & own, new=before < least)
                yield t, k, int(i), ev
                before = n


def position(g, t):
    """The net's input for turn t of a game (train.load's sample, without targets)."""
    laid = g["laid"]
    return dict(owner=g["vor"][t // 10], trail=np.where((laid >= 0) & (laid <= t), g["who"], -1).astype(np.int8),
                heads=g["heads"][t].astype(np.int64), heading=g["heading"][t].astype(np.int64), alive=g["alive"][t],
                target=np.zeros((len(T.HORIZONS), T.N, T.N), np.int8))


def score(p, ev):
    """order, seen, alarm of a per-cell forecast p (the rider's share of each cell at the case's horizon)."""
    lost, kept = p[ev["lost"]], p[ev["kept"]]
    return dict(order=above(kept, lost), seen=float(1 - lost.mean()),
                alarm=float(1 - kept.mean()) if len(kept) else float("nan"))


def load_models(paths):
    models = []
    for path in paths:
        state = torch.load(path, map_location=T.DEVICE)
        T.heads_of(state)
        model = T.Forecast(T.N, 32).to(T.DEVICE)
        model.load_state_dict(state)
        models.append((Path(path).parent.name, model.eval()))
    return models


def rows_of(path, models, every):
    """The cases of one game with their scores, and one warning row per rider, turn and horizon looked at."""
    g = dict(np.load(path))
    by_turn = {}
    for t, k, i, ev in looked(g, every):
        by_turn.setdefault(t, []).append((k, i, ev))
    rows, warnings = [], []
    turns = sorted(by_turn)
    board0 = ((g["laid"] >= 0))
    for b in range(0, len(turns), 8):
        batch = [position(g, t) for t in turns[b:b + 8]]
        x, xn, base, _, alive = (v.to(T.DEVICE) for v in T.batch_tensors(batch, T.N))
        out = []
        with torch.no_grad():
            for _, model in models:
                p = torch.softmax(model(x, xn, base, alive), 1)
                out.append((p.cpu().numpy(), None if model.cut is None else model.cut.cpu().numpy()))
        for j, t in enumerate(turns[b:b + 8]):
            board = (board0 & (g["laid"] <= t)).astype(np.uint8)
            heads = g["heads"][t].astype(np.int64)
            living = np.flatnonzero(g["alive"][t])
            facts = {}
            for k, i, ev in by_turn[t]:
                if i not in facts:
                    own = g["vor"][t // 10] == i
                    facts[i] = own, contested(board, heads[i], heads[living[living != i]]), reach(board, heads[i])
                own, flag, can = facts[i]
                h = T.HORIZONS.index(k)
                w = dict(game=int(g["seed"]), t=t, k=k, rider=i, case=ev is not None, race=flag,
                         territory=float(1 - (own & can).sum() / can.sum()) if can.any() else float("nan"))
                for (name, _), (p, head) in zip(models, out):
                    w[name] = float(1 - p[j, i, h][own].mean()) if own.any() else float("nan")
                    if head is not None:                            # the cut head's own answer: lost cells it expects
                        lg = head[j, i, 2 * T.CUT_K.index(k)][own]
                        w[name + " cut head"] = float((1 / (1 + np.exp(-lg))).sum()) if own.any() else float("nan")
                warnings.append(w)
                if ev is None:
                    continue
                d = steps(board, heads[i]).astype(np.float64)
                row = dict(game=int(g["seed"]), t=t, k=k, rider=i, new=ev["new"], lost=int(ev["lost"].sum()),
                           kept=int(ev["kept"].sum()), distance=above(d[ev["lost"]], d[ev["kept"]]))
                for (name, _), (p, head) in zip(models, out):
                    row[name] = score(p[j, i, h], ev)
                    if head is not None:
                        lg = head[j, i, 2 * T.CUT_K.index(k)]
                        row[name]["label head"] = above(lg[ev["lost"]], lg[ev["kept"]])
                rows.append(row)
    return rows, warnings


def ranking_ci(rows, keys, rng, draws=300):
    """How well each score of `keys` ranks the cases, on the rows where all of them are numbers: the rankings, their
    95% intervals resampling games, the same for each one's difference to the first, the rows and the cases."""
    ok = [r for r in rows if not any(np.isnan(r[key]) for key in keys)]
    y = np.array([r["case"] for r in ok], np.bool_)
    scores = np.array([[float(r[key]) for key in keys] for r in ok]).reshape(len(ok), len(keys))
    games = np.array([r["game"] for r in ok])
    point = np.array([ranking(scores[:, j], y) for j in range(len(keys))])
    of_game = [np.flatnonzero(games == s) for s in np.unique(games)]
    boots = []
    for _ in range(draws if of_game else 0):
        pick = np.concatenate([of_game[s] for s in rng.integers(0, len(of_game), len(of_game))])
        boots.append([ranking(scores[pick, j], y[pick]) for j in range(len(keys))])
    boots = np.array(boots).reshape(-1, len(keys))
    ci = lambda v: tuple(np.nanpercentile(v, [2.5, 97.5])) if len(v) else (float("nan"),) * 2      # noqa: E731
    return ([(point[j], ci(boots[:, j])) for j in range(len(keys))],
            [(point[j] - point[0], ci(boots[:, j] - boots[:, 0])) for j in range(len(keys))], len(ok), int(y.sum()))


def mean_ci(games, values, rng):
    """Mean over cases (nan skipped) and its 95% interval, resampling games."""
    ok = ~np.isnan(values)
    games, values = games[ok], values[ok]
    if len(values) == 0:
        return float("nan"), (float("nan"), float("nan")), 0
    ids, inv = np.unique(games, return_inverse=True)
    sums, counts = np.bincount(inv, values), np.bincount(inv)
    pick = rng.integers(0, len(ids), (1000, len(ids)))
    boots = sums[pick].sum(1) / counts[pick].sum(1)
    return float(values.mean()), tuple(np.percentile(boots, [2.5, 97.5])), len(values)


def report(rows, names, warnings=()):
    rng = np.random.default_rng(0)
    fmt = lambda m: f"{m[0]:.3f} [{m[1][0]:.3f}, {m[1][1]:.3f}]"                               # noqa: E731
    dif = lambda m: f"{m[0]:+.3f} [{m[1][0]:+.3f}, {m[1][1]:+.3f}]"                             # noqa: E731
    for k in T.CUT_K:
        for which in ("all", "new"):
            sel = [r for r in rows if r["k"] == k and (which == "all" or r["new"])]
            if not sel:
                continue
            games = np.array([r["game"] for r in sel])
            print(f"{k} turns ahead, {which}: {len(sel)} cases in {len(set(games.tolist()))} games; cells lost median "
                  f"{np.median([r['lost'] for r in sel]):.0f}; no kept cell of its territory in "
                  f"{sum(r['kept'] == 0 for r in sel)}")
            print(f"   {'territory':16s} order 0.500  seen 0.000  alarm 0.000")
            print(f"   {'distance':16s} order {fmt(mean_ci(games, np.array([r['distance'] for r in sel]), rng))}")
            for name in names:
                keys = [m for m in ("order", "seen", "alarm", "label head") if m in sel[0][name]]
                print(f"   {name:16s} " + "  ".join(
                    f"{m} {fmt(mean_ci(games, np.array([r[name][m] for r in sel]), rng))}" for m in keys))
            for name in names[1:]:
                print(f"   {name + ' - ' + names[0]:16s} " + "  ".join(
                    f"{m} {dif(mean_ci(games, np.array([r[name][m] - r[names[0]][m] for r in sel]), rng))}"
                    for m in ("order", "seen", "alarm", "label head") if m in sel[0][name] and m in sel[0][names[0]]))
    for k in T.CUT_K if warnings else ():
        sel = [w for w in warnings if w["k"] == k]
        keys = ["race", "territory"] + [key for name in names for key in (name, name + " cut head") if key in sel[0]]
        each, to_race, n, cases = ranking_ci(sel, keys, rng)
        print(f"warning {k} turns ahead: {n} riders at a turn in {len({w['game'] for w in sel})} games, {cases} "
              f"become a case; {len(sel) - n} left out (no territory or no cell in reach)")
        for key, m, d in zip(keys, each, to_race):
            print(f"   {key:22s} ranking {fmt(m)}" + (f"   to race {dif(d)}" if key != "race" else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("games")
    ap.add_argument("models", nargs="*")
    ap.add_argument("--every", type=int, default=20, help="turns between the positions looked at (a multiple of 10)")
    ap.add_argument("--limit", type=int, help="only the first N test games")
    ap.add_argument("--out", default=str(HERE / "results" / "cutgate.json"))
    ap.add_argument("--report", help="print the tables of a results file and stop")
    a = ap.parse_args()
    if a.report:
        d = json.load(open(a.report))
        return report(d["rows"], d["models"], d.get("warnings", ()))
    T.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    models = load_models(a.models)
    paths = [p for p in sorted(Path(a.games).glob("*.npz")) if int(np.load(p)["seed"]) % 10 == 0][:a.limit]
    rows, warnings = [], []
    for n, p in enumerate(paths):
        r, w = rows_of(p, models, a.every)
        rows += r
        warnings += w
        if n % 20 == 19:
            print(f"{n + 1} of {len(paths)} games, {len(rows)} cases", file=sys.stderr, flush=True)
    names = [name for name, _ in models]
    Path(a.out).parent.mkdir(exist_ok=True)
    json.dump(dict(games=len(paths), every=a.every, models=names, rows=rows, warnings=warnings), open(a.out, "w"))
    report(rows, names, warnings)


if __name__ == "__main__":
    main()
