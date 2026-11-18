"""Does the cut head tell the escape line from the played line a few moves deep? The 40 confirmed escapes again.

    python depthgate.py MODEL.pt [--out results/depthgate_X.json] [--report results/depthgate_X.json]

hardcases.py asks the net to rank our three moves one ply after the decisive position, where the three boards differ
by one cell. A net that guides a search is asked something else: the search follows each move some moves deep and
scores what it finds there. So, for every escape (../2026-11-08-mistake-finder robust labels) and every depth d: the
position d turns after the decisive one on the line our agent played (the recorded game) and on each stored line
where the escape worked (the label's move, the teacher's next moves, everyone else as recorded or searched: the
runs' own moves). Each position is scored for our rider by today's territory (its Voronoi cells), the cells it can
reach, the forecast's cells at each horizon, the cells kept (territory less the cut head's expected lost cells) and
the share kept (that over territory: the cut head's answer with the size taken out).

Counted per depth, over the escapes whose seal is still more than d turns away on the played line (after it closes,
reach tells the lines apart by itself): the escapes where the score is higher on the escape line than on the played
one (the mean over that escape's working lines; a tie counts half), and the same as a rate with a 95% interval
resampling the escapes. A score that separates the lines at the depths a search reaches (5 to 10) where territory
does not is the one worth carrying into the search.
"""

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hardcases as H  # noqa: E402
import train as T  # noqa: E402
from tron import archive  # noqa: E402
from tron.optimized.fill import nb_region  # noqa: E402

DEPTHS = (1, 2, 5, 10, 15, 20, 30)


def spliced(moves, turn, line):
    """The game's moves up to `turn`, then a stored line's (one string per turn, a letter per rider, '-' = dead)."""
    after = np.array([["FLR".index(c) if c in "FLR" else 0 for c in codes] for codes in line], np.int32)
    return np.concatenate([np.asarray(moves[:turn], np.int32), after.reshape(-1, np.asarray(moves).shape[1])])


def scores_at(model, positions, me):
    """Each position's scores for rider `me` (a dead rider: every score 0)."""
    pred, lost = H.forecast(model, positions)
    out = []
    for j, (board, _, heads, _, alive) in enumerate(positions):
        s = {}
        live = bool(alive[me])
        cells = int((H.voronoi(board, heads, alive)[0] == me).sum()) if live else 0
        s["territory"] = cells
        s["reach"] = int(nb_region(board, heads[me, 0], heads[me, 1]).sum()) if live else 0
        for k, hz in enumerate(T.HORIZONS):
            s[f"forecast {hz}"] = float(pred[j, me, k]) if live else 0.0
        for k, hz in enumerate(T.CUT_K if lost is not None else ()):
            gone = float(lost[j, me, k]) if live else 0.0
            s[f"kept {hz}"] = cells - gone
            s[f"share kept {hz}"] = 1 - gone / cells if cells else 0.0
        out.append(s)
    return out


def tally(rows, depth, rng=None, draws=1000):
    """Over the escapes still open at `depth` (seal further away) that have both lines there: per score, how many
    have it higher on the escape line (ties half), of how many, and the rate's 95% interval resampling escapes."""
    sel = [r for r in rows if r["before_seal"] > depth and str(depth) in r["depths"]]
    out = {}
    for name in (sel[0]["depths"][str(depth)]["played"] if sel else ()):
        wins = np.array([np.sign(np.mean([e[name] for e in r["depths"][str(depth)]["escape"]])
                                 - r["depths"][str(depth)]["played"][name]) / 2 + 0.5 for r in sel])
        ci = (float("nan"),) * 2
        if rng is not None:
            ci = tuple(np.percentile(wins[rng.integers(0, len(wins), (draws, len(wins)))].mean(1), [2.5, 97.5]))
        out[name] = dict(above=float(wins.sum()), of=len(sel), rate=float(wins.mean()), ci=ci)
    return out


def measure(model):
    rows = []
    for f in ("robust_gen1.jsonl.gz", "robust_gen2.jsonl.gz"):
        for e in map(json.loads, gzip.open(HERE.parent / "2026-11-08-mistake-finder" / "results" / f, "rt")):
            if e.get("tag") != "robust":
                continue
            source = "loop/gen_001" if e["seed"] < 2_000_000 else "loop/gen_002"
            g = archive.load(next(r for r in archive.query(source=source) if r["seed"] == e["seed"])["id"])
            t, me = e["mistake_turn"], e["rider"]
            lines = [spliced(g["moves"], t, run["moves"]) for run in e["runs"] if run["escaped"]]
            row = dict(seed=e["seed"], turn=t, rider=me, before_seal=e["before_seal"], lines=len(lines), depths={})
            for d in DEPTHS:
                if t + d > min(len(g["moves"]), *(len(m) for m in lines)):
                    continue
                positions = [H.replay(g["starts"], m, t + d) for m in [g["moves"], *lines]]
                played, *escape = scores_at(model, positions, me)
                row["depths"][str(d)] = dict(played=played, escape=escape)
            rows.append(row)
    return rows


def report(rows):
    rng = np.random.default_rng(0)
    print(f"{len(rows)} escapes, {sum(r['lines'] for r in rows)} working escape lines; the seal on the played line is "
          f"{np.median([r['before_seal'] for r in rows]):.0f} turns after the decisive position (median; "
          f"{min(r['before_seal'] for r in rows)} to {max(r['before_seal'] for r in rows)})")
    for d in DEPTHS:
        res = tally(rows, d, rng)
        if not res:
            continue
        print(f"{d} turns deep, seal still ahead on the played line: {next(iter(res.values()))['of']} escapes; "
              f"score higher on the escape line in (ties half):")
        for name, m in res.items():
            print(f"   {name:16s} {m['above']:4.1f}  rate {m['rate']:.2f} [{m['ci'][0]:.2f}, {m['ci'][1]:.2f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--report", help="print the table of a results file and stop")
    a = ap.parse_args()
    if a.report:
        return report(json.load(open(a.report)))
    T.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(a.model, map_location=T.DEVICE)
    T.heads_of(state)
    model = T.Forecast(H.N, 32).to(T.DEVICE)
    model.load_state_dict(state)
    rows = measure(model.eval())
    out = Path(a.out or HERE / "results" / f"depthgate_{Path(a.model).parent.name}.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows))
    report(rows)


if __name__ == "__main__":
    main()
