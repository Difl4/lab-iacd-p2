"""Branch games (branch.py) as the student's training data, in the formats student.py reads: each branch replayed
in full (the archived game to the root, the simulated turns, the continuation) and written as a game file like
../2026-11-10-root-cnn/build.py's (vor every 10 turns, laid, who, heads, heading, alive, final ranks); and a sample
file like the whole-board net's samples.py: one row per turn from the leaf on and per rider seated by a searcher
(main's MCTS, the hostile variant, the student: their futures are our kind of play), alive and not sealed off.

  value      the rider's real final place among the riders alive at that turn (1 best), samples.py's rule
  visits, q  the search's root statistics for that move (branch.py's root_stats); none when not recorded
  iterations the visits summed (a 1 s search: thousands), 0 without statistics, so student.py's policy rows are
             the recorded ones
  territory  the territory leaf (nb_leaf_value) at that position, the calibration baseline
  split      the branch number's last digit: 0 test, 1 validation, else training

Branches with a move over 1 s (a timeout in the harness: forward played) or dropped ones are left out.

    python build_branches.py OUT_DIR BRANCH_DIR... -> OUT_DIR/games/<b######>.npz, OUT_DIR/samples.npz
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO), str(HERE.parent / "2026-11-08-board-variants")]

from branch import SEARCHERS  # noqa: E402
from agents.mcts.optimized import nb_leaf_value  # noqa: E402
from tron import archive  # noqa: E402
from tron.engine import MOVES  # noqa: E402
from tron.optimized.fill import nb_isolated  # noqa: E402
from tron.optimized.rules import nb_ranks, nb_step  # noqa: E402


def full_moves(b):
    """(T, R) int8 moves: the archived prefix, the simulated turns, the continuation (dead riders 0)."""
    g = archive.load(b["root"])
    prefix = np.asarray(g["moves"], np.int8)[: b["t"]]
    R = prefix.shape[1] if len(prefix) else len(g["starts"])
    rest = []
    for turn in b["sim"] + b["continuation"]:
        row = np.zeros(R, np.int8)
        for j, m in turn.items():
            row[int(j)] = MOVES.index(m)
        rest.append(row)
    return g, np.concatenate([prefix, np.array(rest, np.int8).reshape(-1, R)])


def replay(g, moves):
    """build.py's per-game arrays for a move sequence from the archived starts."""
    from leafbench import voronoi
    n = int(g["size"])
    T, R = moves.shape
    board = np.zeros((n, n), np.uint8)
    heads = np.ascontiguousarray(np.asarray(g["starts"])[:, :2], np.int32)
    heading = np.ascontiguousarray(np.asarray(g["starts"])[:, 2], np.int8)
    board[heads[:, 0], heads[:, 1]] = 1
    alive = np.ones(R, np.bool_)
    death = np.full(R, -1, np.int32)
    laid = np.full((n, n), -1, np.int16)
    who = np.full((n, n), -1, np.int8)
    for i in range(R):
        laid[heads[i, 0], heads[i, 1]] = 0
        who[heads[i, 0], heads[i, 1]] = i
    H = np.zeros((T + 1, R, 2), np.int16); D = np.zeros((T + 1, R), np.int8); A = np.zeros((T + 1, R), np.bool_)
    vor, boards, turn = [], [], 0
    for t in range(T + 1):
        H[t], D[t], A[t] = heads, heading, alive
        boards.append(None)
        if t % 10 == 0:
            vor.append(voronoi(board, heads, alive)[0].astype(np.int8))
        if t == T or alive.sum() <= 1:
            H[t + 1:], D[t + 1:], A[t + 1:] = heads, heading, alive
            if t < T:
                vor.extend([vor[-1]] * (T // 10 + 1 - len(vor)))
            break
        was = alive.copy()
        turn = nb_step(board, heads, heading, alive, death, turn, moves[t].astype(np.int32))
        for i in range(R):
            if was[i] and laid[heads[i, 0], heads[i, 1]] < 0:
                laid[heads[i, 0], heads[i, 1]] = turn
                who[heads[i, 0], heads[i, 1]] = i
    return dict(vor=np.stack(vor), laid=laid, who=who, heads=H, heading=D, alive=A, final=nb_ranks(alive, death))


def main():
    out = Path(sys.argv[1]); (out / "games").mkdir(parents=True, exist_ok=True)
    cols = {k: [] for k in ("game", "turn", "rider", "visits", "q", "value", "iterations", "kind", "split", "territory")}
    games, kept, skipped = [], 0, {"dropped": 0, "slow": 0, "ranks differ": 0}
    for d in sys.argv[2:]:
        for f in sorted(Path(d).glob("[0-9]*.json")):
            b = json.loads(f.read_text())
            if "dropped" in b:
                skipped["dropped"] += 1; continue
            if b.get("slow_moves", 0):
                skipped["slow"] += 1; continue
            num = int(f.stem)
            g, moves = full_moves(b)
            arr = replay(g, moves)
            if not all(abs(arr["final"][int(j)] - r) < 1e-9 for j, r in b["ranks"].items()):
                skipped["ranks differ"] += 1; continue      # the replay is not the game played: never trained on
            gid = f"b{num:06d}"
            split = num % 10 if num % 10 < 2 else 2
            np.savez_compressed(out / "games" / f"{gid}.npz", seed=np.int64(num * 10 + (0 if split == 0 else 1 if split == 1 else 2)),
                                game=gid, source="branch", agents=np.array([]), **arr)
            k = len(games); games.append(gid)
            leaf = b["t"] + len(b["sim"])
            stats = b.get("root_stats", [])
            final = arr["final"]
            lg = arr["laid"]
            n = lg.shape[0]
            for t in range(leaf, len(arr["alive"]) - 1):
                al = arr["alive"][t]
                if al.sum() < 2:
                    break
                board = ((lg >= 0) & (lg <= t)).astype(np.uint8)
                heads = arr["heads"][t].astype(np.int32)
                st = stats[t - leaf] if t - leaf < len(stats) else {}
                for i in np.flatnonzero(al):
                    if b["seats"][i] not in SEARCHERS or nb_isolated(board, heads, al, i):
                        continue
                    better = ((final < final[i]) & al).sum() + 0.5 * (((final == final[i]) & al).sum() - 1)
                    a_ = al.sum()
                    s = st.get(str(i))
                    cols["game"].append(k); cols["turn"].append(t); cols["rider"].append(i)
                    cols["visits"].append(s[:3] if s else [0, 0, 0])
                    cols["q"].append([0.0 if np.isnan(x) else x for x in s[3:]] if s else [0.0, 0.0, 0.0])
                    cols["iterations"].append(int(sum(s[:3])) if s else 0)
                    cols["kind"].append(-1)
                    cols["value"].append((a_ - 1 - better) / max(1, a_ - 1))
                    cols["split"].append(split)
                    cols["territory"].append(nb_leaf_value(board, heads, al.copy(), al.copy(), i, int(a_)))
            kept += 1
    dt = {"game": np.int32, "turn": np.int16, "rider": np.int8, "visits": np.int32, "q": np.float16, "value": np.float32,
          "iterations": np.int32, "kind": np.int8, "split": np.int8, "territory": np.float32}
    np.savez(out / "samples.npz", games=np.array(games), **{k: np.array(v, dt[k]) for k, v in cols.items()})
    sp = np.array(cols["split"])
    print(f"{kept} branches ({skipped}); {len(sp)} samples: train {np.sum(sp >= 2)}, val {np.sum(sp == 1)}, test {np.sum(sp == 0)}; "
          f"with search statistics {int(np.sum(np.array(cols['iterations']) > 0))}")


if __name__ == "__main__":
    main()
