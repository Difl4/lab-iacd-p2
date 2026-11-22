"""Does the staff table need refitting? (22 Nov, Tiago: we have many more of the staff's games now.) The table play()
uses (agents/mcts/weights/straight_staff_open.json) was fitted on the staff's games of 9-12 Nov (seeds 1-16). Here it
is scored against refits on later days, on held-out days: the other teams' open decisions (not yet sealed off, our
team left out), mean log-likelihood of the move actually played (predict.py's model of P(straight), the rest split
evenly over the legal turns), plain and with the in-game counting the agent applies (predict.OnlineTeam, strength 20 =
play()'s DEFAULT_COUNT). The interval treats decisions as independent, so it is too narrow.

    python table_refit.py        # the archive's weekly/* games -> results/table_refit.txt
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO)]
import predict as Pr  # noqa: E402
from tron import archive  # noqa: E402

US = "the-gummy-bears"


class Table:
    """A table file's P(straight) as a predict.py model."""

    def __init__(self, t):
        self.t = t

    def fit(self, rows):
        return self

    def p(self, d):
        return self.t[f"{d['prev']},{d['nfree']},{Pr.wall_bucket(max(1, d['wall']))}"]

    def observe(self, d):
        pass


def table_of(model):
    return {f"{prev},{nfree},{b}": model.p(dict(prev=prev, nfree=nfree, wall=Pr.WALL[b][0], legal=np.ones(3, bool)))
            for prev in (0, 1) for nfree in (2, 3) for b in range(1, len(Pr.WALL))}


def decisions():
    rows = []
    for r in archive.query():
        if r["source"].startswith("weekly/"):
            for d in Pr.game_decisions((r, None)):
                d["seed"] = r["staff_seed"]
                rows.append(d)
    return [d for d in rows if not d["sealed"]]


def main():
    rows = decisions()
    others = lambda ds: [d for d in ds if d["team"] != US]  # noqa: E731
    shipped = json.loads((REPO / "agents/mcts/weights/straight_staff_open.json").read_text())["table"]
    out = []
    for lo, hi in ((41, 44), (37, 44)):
        test = others([d for d in rows if lo <= d["seed"] <= hi])
        train = [d for d in rows if d["seed"] < lo]
        arms = {"shipped (seeds 1-16)": Table(shipped),
                f"refit seeds 1-{lo - 1}, all teams": Table(table_of(Pr.MarkovFeatures().fit(train))),
                f"refit seeds 1-{lo - 1}, others only": Table(table_of(Pr.MarkovFeatures().fit(others(train)))),
                f"refit seeds 17-{lo - 1}, others only": Table(table_of(Pr.MarkovFeatures().fit(
                    others([d for d in train if d["seed"] > 16]))))}
        out.append(f"test seeds {lo}-{hi}: {len(test)} open decisions of other teams; train {len(train)}")
        base = None
        for name, m in arms.items():
            ll = np.array([np.log(Pr.distribution(m.p(d), d["legal"])[d["move"]]) for d in test])
            online = Pr.OnlineTeam(m, strength=20.0)
            online.fit([])
            ll2, _, _ = Pr.score(online, test)
            base = ll if base is None else base
            dd = ll - base
            out.append(f"  {name:34s} log-lik {ll.mean():.4f} (vs shipped {dd.mean():+.4f} "
                       f"±{1.96 * dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) | with counting 20: {ll2:.4f}")
    text = "\n".join(out)
    print(text)
    (HERE / "results" / "table_refit.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
