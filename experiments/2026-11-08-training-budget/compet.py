"""The competition's own search on the budget positions: play() with its defaults (net1, opponents within 7
cells by the net, the 1 s clock, one tree per core: run under taskset with the competition's 8 cores).

    taskset -c 0-7 python compet.py POSITIONS.pkl OUT.jsonl --seeds 4
One position at a time, nothing beside it; per position the move of each seed and the root visits it reached.
"""
import argparse, json, pickle, sys, time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("positions")
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, default=4)
    a = ap.parse_args()
    from agents.mcts import play as P
    ps = pickle.load(open(a.positions, "rb"))
    with open(a.out, "w") as f:
        for k, p in enumerate(ps):
            moves, times, visits = [], [], []
            for s in range(a.seeds):
                P._seed = lambda h, b, s=s: 7_919 * (s + 1) + int(b.sum())
                P._reuse["tree"] = None
                t = time.perf_counter()
                moves.append(P.play(p["board"].copy(), p["me"], p["opp"]))
                times.append(time.perf_counter() - t)
                visits.append(int(P._forest["trees"][1][:, 0].sum()))
            f.write(json.dumps(dict(seed=p["seed"], turn=p["turn"], rider=p["rider"], alive=p["alive"], trees=P.threads(),
                                    moves=moves, times=times, root_visits=visits)) + "\n")
            f.flush()
            print(f"{k + 1}/{len(ps)}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
