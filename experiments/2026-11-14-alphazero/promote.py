"""Promotion gate of a run: self-play uses RUN/best.pt; every --every versions the newest version (RUN/nets/) plays the
best head to head (h2h.py: --seeds seeds, each twice with the seats swapped) and replaces it unless CLEARLY WORSE
(its rank difference's whole 95% interval above 0). The first version becomes the best unconditionally. Every gate
appends a line to RUN/promote.log (and, with --anchor, every new best's result against that fixed net to
RUN/anchor.log); its games are stored in RUN/h2h/vC_vB/.

    python promote.py RUN [--every 10 --seeds 20 --sims 64]
"""
import argparse, json, os, shutil, time
from pathlib import Path

import torch

import h2h
import selfplay as S


def versions(run):
    return sorted(int(f.stem[1:]) for f in (run / "nets").glob("v*.pt"))


def install(run, v):
    tmp = run / "best.pt.tmp"
    shutil.copy(run / "nets" / f"v{v:04d}.pt", tmp)
    os.replace(tmp, run / "best.pt")
    json.dump({"version": v}, open(run / "best.json", "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--first", type=int, default=8_000_000)
    ap.add_argument("--sims", type=int, default=64); ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--riders", type=int, default=4); ap.add_argument("--once", action="store_true")
    ap.add_argument("--anchor", default="", help="a fixed old net: every new best also plays it (cumulative check)")
    ap.add_argument("--anchor-seeds", type=int, default=20); ap.add_argument("--anchor-first", type=int, default=8_100_000)
    a = ap.parse_args()
    run = Path(a.run)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    S.HALF = dev.type == "cuda" and torch.cuda.get_device_capability()[0] >= 7
    log = open(run / "promote.log", "a")
    while True:
        vs = versions(run)
        best = json.load(open(run / "best.json"))["version"] if (run / "best.json").exists() else None
        if best is None and vs:
            install(run, vs[0]); best = vs[0]
            log.write(json.dumps({"version": vs[0], "promoted": True, "first": True}) + "\n"); log.flush()
        if best is not None and vs and vs[-1] - best >= a.every:
            cand = vs[-1]
            out = run / "h2h" / f"v{cand:04d}_v{best:04d}"; out.mkdir(parents=True, exist_ok=True)
            nets = [S.load_net(str(run / "nets" / f"v{cand:04d}.pt"), dev), S.load_net(str(run / "best.pt"), dev)]
            t0 = time.time()
            games = h2h.play(nets, list(range(a.first, a.first + a.seeds)), a, dev, out)
            m, lo, hi, d = h2h.score(games, a.riders)
            promoted = not lo > 0
            if promoted:
                install(run, cand)
                if a.anchor:                                   # cumulative check: the new best vs the fixed anchor
                    out2 = run / "anchor" / f"v{cand:04d}"; out2.mkdir(parents=True, exist_ok=True)
                    g2 = h2h.play([nets[0], S.load_net(a.anchor, dev)],
                                  list(range(a.anchor_first, a.anchor_first + a.anchor_seeds)), a, dev, out2)
                    m2, lo2, hi2, d2 = h2h.score(g2, a.riders)
                    r2 = {"best": cand, "anchor": a.anchor, "best_minus_anchor": m2, "low": lo2, "high": hi2,
                          "games": len(g2)}
                    json.dump(dict(r2, per_seed=d2), open(out2 / "result.json", "w"))
                    with open(run / "anchor.log", "a") as f:
                        f.write(json.dumps(r2) + "\n")
            r = {"candidate": cand, "best": best, "cand_minus_best": m, "low": lo, "high": hi, "promoted": promoted,
                 "games": len(games), "seconds": round(time.time() - t0)}
            json.dump(dict(r, per_seed=d), open(out / "result.json", "w"))
            log.write(json.dumps(r) + "\n"); log.flush(); print(json.dumps(r), flush=True)
        if a.once:
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
