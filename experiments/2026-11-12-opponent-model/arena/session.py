"""One session of the counting arena: GAMES games played in THIS process, one after the other, so whatever the
agents keep in module memory lasts the session (as it would if the tournament's harness keeps one process for a
run: 4 games in a weekly run, 16 in the final). Seats are shuffled by each game's seed. One file per game, in
tron.evaluate's format plus a "session" entry; every game's moves are saved.

    python session.py --out DIR --first SEED --games 4 [--mm-time 0.25] [--max-turns N]

The agents' settings come from the environment (run_sessions.sh)."""

import argparse
import json
import random
import sys
import time
from pathlib import Path

OURS = ["agents.mcts.play:play", "agents.mcts.play:play_b", "agents.mcts.play:play_c", "agents.mcts.play:play_d",
        "agents.mcts.play:play_e"]
OTHERS = ["agents.mm_fill.play:play", "agents.mm_fill.play:play", "agents.mm_ordering.play:play",
          "agents.mm_ordering.play:play", "agents.mm_paranoid_all.play:play", "agents.mm_brs.play:play",
          "agents.greedy_space.play:play"]
SEATS = OURS * 2 + OTHERS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--mm-time", type=float, default=0.25, help="the minimax agents' seconds per move (theirs: 0.75)")
    ap.add_argument("--max-turns", type=int, default=2000)
    a = ap.parse_args()
    from tron.evaluate import evaluate
    import agents.mm_paranoid_all.search as mm
    mm.TIME_LIMIT = a.mm_time
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    assert len(SEATS) == 17
    for g in range(a.games):
        seed = a.first + g
        lineup = SEATS[:]
        random.Random(seed).shuffle(lineup)
        start = time.time()
        report = evaluate({s: s for s in set(lineup)}, lineup, games=1, seed=seed, max_turns=a.max_turns,
                          timeout=1.0, workers=1, stop_sealed=True)
        tmp = out / f".seed_{seed}.tmp"
        report.save(tmp)
        data = json.loads(tmp.read_text())
        data["session"] = {"first": a.first, "game": g, "games": a.games, "mm_time": a.mm_time}
        tmp.write_text(json.dumps(data))
        tmp.rename(out / f"seed_{seed}.json")
        import agents.mcts.play as ours
        carried = {k.replace("MCTS_NET", "play"): int(v[:, 0].sum()) for k, v in ours._field.items()}
        print(f"seed {seed} (game {g + 1} of {a.games}): {time.time() - start:.0f} s; decisions carried from "
              f"earlier games, per entry: {carried}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
