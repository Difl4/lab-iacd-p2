"""One session of the realistic field (field_seats.py): GAMES games in this process, one after the other. Each game's
16 seats = FIELD's 15 opponents + the TEST seat, in an order fixed by the game's seed alone (the test seat a
placeholder), so a different test agent sits in the same seat of the same game: paired comparisons, no clones.
    python session_field.py --test field_seats:deployed --out DIR --first SEED --games N [--max-turns 2000]"""
import argparse, json, random, sys, time
from pathlib import Path


def lineup(seed, test):
    import os
    import field_seats as S
    pool = os.environ.get("ES_POOL")
    if pool == "train":
        seats = random.Random(seed * 7 + 1).sample(S.POOL_TRAIN, 15) + ["TEST"]
    elif pool == "heldout":
        seats = list(S.POOL_HELDOUT) + random.Random(seed * 7 + 2).sample(S.POOL_TRAIN, 15 - len(S.POOL_HELDOUT)) + ["TEST"]
    else:
        seats = S.FIELD + ["TEST"]
    random.Random(seed).shuffle(seats)
    return [test if s == "TEST" else s for s in seats]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--first", type=int, required=True); ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--max-turns", type=int, default=2000)
    a = ap.parse_args()
    import field_seats  # noqa: F401  (clocks set, seats warmed before the first move)
    from tron.evaluate import evaluate
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for g in range(a.games):
        seed = a.first + g
        seats = lineup(seed, a.test)
        start = time.time()
        report = evaluate({s: s for s in set(seats)}, seats, games=1, seed=seed, max_turns=a.max_turns, timeout=600,
                          workers=1, stop_sealed=True)
        tmp = out / f".seed_{seed}.tmp"; report.save(tmp)
        data = json.loads(tmp.read_text()); data["session"] = dict(test=a.test, test_seat=seats.index(a.test), first=a.first, game=g)
        import field_seats as S
        obj = getattr(S, a.test.split(":")[1])
        if hasattr(obj, "stats"):                           # the exploit seat: moves, labelled moves, its own seconds (cumulative)
            data["session"]["test_stats"] = dict(obj.stats)
        tmp.write_text(json.dumps(data)); tmp.rename(out / f"seed_{seed}.json")
        print(f"seed {seed}: {time.time() - start:.0f} s, test seat {seats.index(a.test)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
