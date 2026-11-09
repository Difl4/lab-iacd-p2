"""The trap puzzle (tron/puzzles.py) for our MCTS at doubling budgets and for the minimax agents at their own clock.

    python puzzle_run.py OUT.json --workers 9
Cases: trap (A to move, forward shuts B in), escape (B to move, forward gets out), hopeless (B to move, lost if A
plays it right; forward keeps the chance and costs nothing). Distances 2..40; MCTS: 8 seeds per budget.
"""
import argparse, importlib, json, os, sys
from concurrent.futures import ProcessPoolExecutor

DISTANCES = (2, 4, 8, 16, 32, 40)
BUDGETS = (25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800)
SEEDS = 8
CASES = {"trap": (0, 1, 0), "escape": (1, 0, 1), "hopeless": (0, 1, 1)}   # a = d + x, b = d + y, rider to move
MINIMAX = ("mm_alphabeta", "mm_iterative", "mm_delay_loss", "mm_paranoid")


def mcts(job):
    case, d, budget = job
    os.environ.update(MCTS_THREADS="1", MCTS_ITERATIONS=str(budget))
    from agents.mcts import play as P
    from tron.puzzles import trap
    x, y, i = CASES[case]
    p = trap(d + x, d + y)
    out = []
    for s in range(SEEDS):
        P._seed = lambda h, b, s=s: 7_919 * (s + 1) + d
        P._reuse["tree"] = None
        out.append(P.play(*p["observation"](i)))
    return case, d, budget, out


def minimax(job):
    case, d, name = job
    from tron.puzzles import trap
    x, y, i = CASES[case]
    play = importlib.import_module(f"agents.{name}.play").play
    return case, d, name, play(*trap(d + x, d + y)["observation"](i))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    res = {"mcts": {}, "minimax": {}}
    with ProcessPoolExecutor(a.workers) as ex:
        for case, d, budget, moves in ex.map(mcts, [(c, d, b) for c in CASES for d in DISTANCES for b in BUDGETS]):
            res["mcts"][f"{case}:{d}:{budget}"] = moves
            print(case, d, budget, sum(m == "forward" for m in moves), "/", SEEDS, file=sys.stderr, flush=True)
        for case, d, name, move in ex.map(minimax, [(c, d, n) for c in CASES for d in DISTANCES for n in MINIMAX]):
            res["minimax"][f"{case}:{d}:{name}"] = move
    json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
