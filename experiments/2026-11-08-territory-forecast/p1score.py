"""Score p1train eval.json files (or .json.gz) against the gate: does the forecast order the riders better than today's territory?

    python p1score.py runs/r32/eval.json [...]

Pair-order accuracy (concordance): over pairs of riders alive at t with different final ranks, the share the
predictor orders like the final ranking (ties 0.5). Per source (loop / open) and alive bucket.
Predictors: current Voronoi cells (today's leaf input), forecast mass at each horizon, map-weighted Voronoi
(min of current share and forecast share, per block), and the oracle (true Voronoi cells at t+h).
Collapse (cells at t+k <= half, or dead), k = 10 / 30: AUC of forecast ratio mass_k / cells_t vs two
territory baselines (cells_t, and the last 10 turns' trend cells_t / cells_{t-10}). Bootstrap over games for
the opening bucket's difference forecast - Voronoi.
"""

import gzip
import json
import sys
from collections import defaultdict

import numpy as np

B = ((15, 17), (10, 14), (5, 9), (2, 4))


def bucket(n):
    return next(f"{lo}-{hi}" for lo, hi in B if lo <= n <= hi)


def pairs(value, final, alive):
    idx = np.flatnonzero(alive)
    good = tot = 0.0
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            if final[i] == final[j]:
                continue
            tot += 1
            s = (value[i] - value[j]) * (final[j] - final[i])     # higher value should mean better (smaller) rank
            good += 1.0 if s > 0 else 0.5 if s == 0 else 0.0
    return good, tot


def auc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    if label.all() or not label.any():
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    # average ranks for ties
    for v in np.unique(score):
        m = score == v
        ranks[m] = ranks[m].mean()
    pos = label.sum()
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / (pos * (~label).sum()))


def main():
    for path in sys.argv[1:]:
        e = json.load((gzip.open if path.endswith(".gz") else open)(path, "rt"))
        H = e["horizons"]
        print(f"\n## res {e['res']}: best val loss {e['best_val']:.4f}, {e['ms_per_position']:.1f} ms per position "
              f"(17 riders, 1 thread), test positions {len(e['rows'])}")
        conc = defaultdict(lambda: np.zeros(2))
        per_game = defaultdict(lambda: np.zeros(2))
        coll = defaultdict(list)
        for r in e["rows"]:
            al = np.array(r["alive"], bool)
            final = np.array(r["final"])
            cells = np.array(r["cells"], float)
            mass = np.array(r["mass"])            # (R, H)
            wt = np.array(r["weighted"])
            truth = np.array(r["truth"])
            b = bucket(int(al.sum()))
            preds = {"voronoi": cells}
            for k, h in enumerate(H):
                preds[f"mass {h}"] = mass[:, k]
                preds[f"weighted {h}"] = wt[:, k]
                preds[f"oracle {h}"] = truth[:, k]
            for name, v in preds.items():
                g, t = pairs(v, final, al)
                conc[(r["source"], b, name)] += (g, t)
                if b == "15-17":
                    per_game[(r["source"], r["seed"], name)] += (g, t)
            prev = np.array(r["prev"], float)
            for k in ("10", "30"):
                if k not in r["later"]:
                    continue
                later = np.array(r["later"][k], float)
                hk = H.index(int(k)) if int(k) in H else H.index(k)
                for i in np.flatnonzero(al):
                    if cells[i] <= 0:
                        continue
                    lab = later[i] <= cells[i] / 2
                    coll[(r["source"], k)].append((lab, -mass[i, hk] / cells[i], -cells[i], -cells[i] / max(prev[i], 1)))
        names = ["voronoi"] + [f"{p} {h}" for p in ("mass", "weighted") for h in H] + [f"oracle {h}" for h in H]
        for src in ("loop", "open"):
            print(f"\n{src}: pair-order accuracy by riders alive (pairs in brackets for the first column)")
            print("predictor | " + " | ".join(f"{lo}-{hi}" for lo, hi in B))
            for name in names:
                cells_ = []
                for lo, hi in B:
                    g, t = conc[(src, f"{lo}-{hi}", name)]
                    cells_.append(f"{g / t:.3f}" if t else "-")
                print(f"{name} | " + " | ".join(cells_))
            # bootstrap over games, opening bucket: best weighted/mass horizon minus voronoi
            seeds = sorted({s for (so, s, n) in per_game if so == src})
            if seeds:
                rng = np.random.default_rng(0)
                for name in [f"weighted {h}" for h in H] + [f"mass {h}" for h in H]:
                    d = []
                    for _ in range(2000):
                        pick = rng.choice(seeds, len(seeds))
                        a = sum(per_game[(src, s, name)] for s in pick)
                        v = sum(per_game[(src, s, "voronoi")] for s in pick)
                        d.append(a[0] / a[1] - v[0] / v[1])
                    print(f"  15-17, {name} - voronoi: {np.mean(d):+.3f} [{np.percentile(d, 2.5):+.3f}, "
                          f"{np.percentile(d, 97.5):+.3f}] over {len(seeds)} games")
            for k in ("10", "30"):
                rows = coll[(src, k)]
                if not rows:
                    continue
                a = np.array(rows, float)
                print(f"  collapse within {k}: {len(a)} rows, {100 * a[:, 0].mean():.1f}% collapse; AUC forecast "
                      f"{auc(a[:, 1], a[:, 0]):.3f}, cells now {auc(a[:, 2], a[:, 0]):.3f}, "
                      f"trend {auc(a[:, 3], a[:, 0]):.3f}")


if __name__ == "__main__":
    main()
