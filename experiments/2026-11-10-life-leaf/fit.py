"""Fit the lifetime estimate of agents/mcts life_value on the stored games, and check it on held-out games.

Every 128x128 game without obstacles in data/games is replayed; every STEP turns, for every living rider:
owned, front, even (agents.mcts.standard.front_territory), the territory leaf_value uses, and the turns it
still lived. Riders alive when the game stopped are censored (we only know they lived at least that long).

Fit: remaining life = LIFE_OWNED * owned + LIFE_FRONT * front + LIFE_BASE, least squares on the riders still in
contact (front > 0) that died, in the training games (seed not divisible by 10).
Check, on the test games (seed divisible by 10): of the pairs of riders alive at the same turn whose death turns
differ, the share that each estimate orders right (the one estimated longer dies later), as in
experiments/2026-11-08-territory-forecast. Sealed-off riders: how close the colour bound is to the turns lived.

    python experiments/2026-11-10-life-leaf/fit.py            # writes results/rows.npz and results/fit.txt
"""

import multiprocessing
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agents.mcts.standard import front_territory  # noqa: E402
from tron import archive  # noqa: E402
from tron.standard.rules import step  # noqa: E402

STEP = 50                     # turns between sampled positions
HERE = Path(__file__).parent
COLUMNS = ("game", "test", "turn", "riders", "owned", "front", "even", "lived", "censored")


def replay(row):
    """Rows (one per living rider per sampled turn) of one stored game, as a list of tuples in COLUMNS order."""
    game = archive.load(row["id"])
    n, starts, moves = game["size"], game["starts"], game["moves"]
    R = starts.shape[0]
    board = np.zeros((n, n), np.uint8)
    heads = starts[:, :2].astype(np.int32).copy()
    heading = starts[:, 2].astype(np.int8).copy()
    for r, c in heads:
        board[r, c] = 1
    alive = np.ones(R, np.bool_)
    death = np.full(R, -1, np.int32)
    samples = []
    turn = 0
    for t in range(moves.shape[0]):
        if turn % STEP == 0 and alive.sum() > 1:
            owned, front, even = front_territory(board, heads, alive)
            samples.append((turn, alive.copy(), owned, front, even))
        turn = step(board, heads, heading, alive, death, turn, moves[t].astype(np.int32))
        if alive.sum() <= 1:
            break
    end = turn
    test = row.get("seed") is not None and int(row["seed"]) % 10 == 0
    out = []
    for turn, was_alive, owned, front, even in samples:
        for i in np.flatnonzero(was_alive):
            died = death[i] >= 0
            lived = (death[i] if died else end) - turn
            out.append((row["id"], test, turn, int(was_alive.sum()), int(owned[i]), int(front[i]), int(even[i]),
                        int(lived), not died))
    return out


def concordance(rows, score):
    """Share of pairs (same game, same turn, different turns lived, at least one death) ordered right by score."""
    right = total = 0
    key = rows["game"].astype(str) + ":" + rows["turn"].astype(str)
    order = np.argsort(key, kind="stable")
    k = 0
    while k < len(order):
        j = k
        while j < len(order) and key[order[j]] == key[order[k]]:
            j += 1
        idx = order[k:j]
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                x, y = idx[a], idx[b]
                if rows["lived"][x] == rows["lived"][y]:
                    continue
                longer, shorter = (x, y) if rows["lived"][x] > rows["lived"][y] else (y, x)
                if rows["censored"][shorter]:
                    continue        # it may outlive the other: unknown
                total += 1
                if score[longer] > score[shorter]:
                    right += 1
                elif score[longer] == score[shorter]:
                    right += 0.5
        k = j
    return right / max(1, total), total


def main():
    games = [r for r in archive.index() if r["size"] == 128 and not r.get("layout") and r["riders"] >= 4]
    with multiprocessing.Pool() as pool:
        parts = pool.map(replay, games, chunksize=4)
    flat = [x for part in parts for x in part]
    rows = {name: np.array([x[k] for x in flat]) for k, name in enumerate(COLUMNS)}
    (HERE / "results").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "results" / "rows.npz", **rows)

    contact = rows["front"] > 0
    train = contact & ~rows["test"] & ~rows["censored"]
    X = np.column_stack([rows["owned"][train], rows["front"][train], np.ones(train.sum())])
    (a, b, c), *_ = np.linalg.lstsq(X, rows["lived"][train].astype(float), rcond=None)

    sealed = ~contact & ~rows["censored"] & (rows["owned"] > 0)
    bound = np.minimum(rows["owned"], 2 * np.minimum(rows["even"], rows["owned"] - rows["even"]) + 1)
    estimate = np.where(contact, np.maximum(0, a * rows["owned"] + b * rows["front"] + c), bound)

    test = rows["test"]
    sub = {k: v[test] for k, v in rows.items()}
    lines = [
        f"games: {len(games)} (128x128, no obstacles, 4+ riders); rows: {len(flat)}, every {STEP} turns",
        f"fit on {train.sum()} rows (in contact, died, training games):",
        f"  remaining life = {a:.4f} * owned + {b:.4f} * front + {c:.1f}",
        f"sealed off and died: {sealed.sum()} rows; turns lived / colour bound: median "
        f"{np.median(rows['lived'][sealed] / bound[sealed]):.3f}",
        f"test games: {len(set(sub['game']))}; pairs ordered right (higher = better):",
    ]
    for name, score in (("territory (leaf_value)", sub["owned"]), ("life (life_value)", estimate[test])):
        share, pairs = concordance(sub, score)
        lines.append(f"  {name:24s} {share:.4f} of {pairs} pairs")
    for riders in sorted(set(sub["riders"])):
        pick = sub["riders"] == riders
        if pick.sum() < 50:
            continue
        part = {k: v[pick] for k, v in sub.items()}
        t, _ = concordance(part, part["owned"])
        l, pairs = concordance(part, estimate[test][pick])
        lines.append(f"    {riders:2d} riders alive: territory {t:.4f}, life {l:.4f} ({pairs} pairs)")
    text = "\n".join(lines)
    (HERE / "results" / "fit.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
