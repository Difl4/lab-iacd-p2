"""Every model we have on one scale: a Bradley-Terry rating from who outlived whom, over saved tron.evaluate runs.

Each folder under the results root is one run set: tron.evaluate files plus names.json, the model each lineup
entry was ({"agents.mcts.play:play_b": "MCTS net1", ...}; the files cannot say, as the agents' environment
variables are not recorded; an entry left out is named by its agent folder). Every pair of seats of different
models in a game is a match won by the one that finished ahead, so models that never met are still placed
through the ones they did meet. Scores are on the Elo scale, centred on the average model; intervals resample
games. Full games and games stopped once everyone was sealed off (--stop-sealed, "open") are kept apart.

    python -m tron.ranking add RUNS NAME FILE... --name SPEC=MODEL ...   # copy a run set in, ranks only
"""

import argparse
import json
from pathlib import Path

import numpy as np

ITERATIONS = 200
PRIOR = 0.5            # wins and losses each model gets against an average one, so a perfect record stays finite


def _model(spec, names):
    return names.get(spec, spec.split(".")[1] if spec.startswith("agents.") else spec)


def load_files(files, names, run, riders=17, size=128):
    out = []
    for f in files:
        d = json.loads(Path(f).read_text())
        if len(d["lineup"]) != riders or d["size"] != size:
            continue
        mode = "open" if d.get("stop_sealed") else "full"
        for res in d["results"]:
            out.append({"seats": [(_model(s, names), float(r["rank"])) for s, r in zip(d["lineup"], res)],
                        "mode": mode, "run": run})
    return out


def load(root, riders=17, size=128):
    """Every game of every run set under `root` at this setting: {"seats": [(model, rank)], "mode", "run"}."""
    games = []
    for run in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        names = json.loads((run / "names.json").read_text()) if (run / "names.json").exists() else {}
        files = [f for f in sorted(run.glob("*.json")) if f.name != "names.json"]
        games += load_files(files, names, run.name, riders, size)
    return games


def _wins(games, models):
    idx = {m: i for i, m in enumerate(models)}
    w = np.zeros((len(models), len(models)))
    for g in games:
        seats = g["seats"]
        for a in range(len(seats)):
            for b in range(a + 1, len(seats)):
                (ma, ra), (mb, rb) = seats[a], seats[b]
                if ma == mb:
                    continue
                i, j = idx[ma], idx[mb]
                win = 1.0 if ra < rb else 0.5 if ra == rb else 0.0
                w[i, j] += win
                w[j, i] += 1 - win
    return w


def _fit(w):
    n = w + w.T
    p = np.ones(len(w))
    for _ in range(ITERATIONS):
        wins = w.sum(1) + PRIOR
        p = wins / ((n / (p[:, None] + p[None, :])).sum(1) + 2 * PRIOR / (p + 1))
        p /= np.exp(np.log(p).mean())
    return 400 * np.log10(p)


def rating(games, resamples=1000, seed=0):
    """Rows best first: model, score, low, high (95%), games played, mean rank over its games."""
    models = sorted({m for g in games for m, _ in g["seats"]})
    score = _fit(_wins(games, models))
    rng = np.random.default_rng(seed)
    boot = np.array([_fit(_wins([games[k] for k in rng.integers(len(games), size=len(games))], models))
                     for _ in range(resamples)])
    rows = []
    for i, m in enumerate(models):
        mine = [np.mean([r for mm, r in g["seats"] if mm == m]) for g in games if any(mm == m for mm, _ in g["seats"])]
        rows.append({"model": m, "score": float(score[i]), "low": float(np.percentile(boot[:, i], 2.5)),
                     "high": float(np.percentile(boot[:, i], 97.5)), "games": len(mine), "mean_rank": float(np.mean(mine))})
    return sorted(rows, key=lambda r: -r["score"])


def head_to_head(games):
    """(models, share[i][j] of i-j seat pairs i finished ahead in, count[i][j] games they shared)."""
    models = sorted({m for g in games for m, _ in g["seats"]})
    w = _wins(games, models)
    n = w + w.T
    count = np.zeros_like(w, dtype=int)
    idx = {m: i for i, m in enumerate(models)}
    for g in games:
        present = sorted({idx[m] for m, _ in g["seats"]})
        for i in present:
            for j in present:
                count[i, j] += i != j
    share = np.divide(w, n, out=np.full_like(w, np.nan), where=n > 0)
    return models, share.tolist(), count.tolist()


def table(rows):
    """The rating as an HTML table with each interval drawn as a bar."""
    lo, hi = min(r["low"] for r in rows), max(r["high"] for r in rows)
    x = lambda v: 100 * (v - lo) / (hi - lo or 1)                                   # noqa: E731
    body = "".join(
        f"<tr><td>{k + 1}</td><td>{r['model']}</td><td>{r['score']:+.0f}</td><td>[{r['low']:+.0f}, {r['high']:+.0f}]</td>"
        f"<td><div style='position:relative;width:220px;height:10px;background:#8881'>"
        f"<div style='position:absolute;left:{x(r['low']):.1f}%;width:{x(r['high']) - x(r['low']):.1f}%;height:10px;"
        f"background:#2f6fd680'></div><div style='position:absolute;left:{x(r['score']):.1f}%;width:2px;height:10px;"
        f"background:#2f6fd6'></div></div></td><td>{r['games']}</td><td>{r['mean_rank']:.2f}</td></tr>"
        for k, r in enumerate(rows))
    return ("<table><tr><th>#</th><th>model</th><th>rating</th><th>95%</th><th></th><th>games</th>"
            f"<th>mean rank</th></tr>{body}</table>")


def matrix(models, share, count):
    """Head to head as an HTML table: the share of seat pairs the row's model finished ahead in."""
    head = "".join(f"<th>{m}</th>" for m in models)
    rows = "".join(
        f"<tr><th>{a}</th>" + "".join(
            "<td>—</td>" if i == j or not count[i][j] else
            f"<td style='background:hsla({120 * share[i][j]:.0f},60%,50%,.35)'>{share[i][j]:.2f}</td>"
            for j in range(len(models))) + "</tr>"
        for i, a in enumerate(models))
    return f"<table><tr><th></th>{head}</tr>{rows}</table>"


def add(root, name, files, names):
    """Copy a run set in as `root/name`: each file with only the lineup, setting and ranks, plus names.json."""
    out = Path(root) / name
    if out.exists():
        raise ValueError(f"{out} exists: a run set is added once")
    out.mkdir(parents=True)
    for f in files:
        d = json.loads(Path(f).read_text())
        slim = {k: d[k] for k in ("lineup", "size", "max_turns", "seeds")}
        slim["stop_sealed"] = bool(d.get("stop_sealed"))
        slim["results"] = [[{k: r[k] for k in ("rank", "survived", "incidents") if k in r} for r in g] for g in d["results"]]
        (out / Path(f).name).write_text(json.dumps(slim))
    (out / "names.json").write_text(json.dumps(names, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("runs")
    a.add_argument("name")
    a.add_argument("files", nargs="+")
    a.add_argument("--name", action="append", default=[], metavar="SPEC=MODEL", dest="names")
    args = ap.parse_args()
    add(args.runs, args.name, args.files, dict(n.split("=", 1) for n in args.names))


if __name__ == "__main__":
    main()
