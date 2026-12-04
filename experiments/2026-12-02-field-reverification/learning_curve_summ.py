"""Learning curve summary: held-out escape rate (143 fixed held-out blunders, top legal move an escape) by share of the
574 training blunder rows, over 5 seeds (subsample + training). Pass 3 = the recipe's net; mean of passes 2-3 also shown
(pass-to-pass noise). Gain per doubling of rows: slope of escape on log2(rows) over fractions > 0, CI by bootstrap over
held-out positions and seeds together."""
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
runs = [json.load(open(f)) for f in glob.glob(f"{HERE}/f*_s*.json")]
fracs = sorted({r["frac"] for r in runs}); seeds = sorted({r["sub_seed"] for r in runs})
H = {}                                                   # (frac, seed) -> [pass3 hits, mean pass2-3 hits]
for r in runs:
    h3 = np.array(r["hits"]["pass 3"], float); h23 = (np.array(r["hits"]["pass 2"], float) + h3) / 2
    H[r["frac"], r["sub_seed"]] = (h3, h23)
base = np.array(runs[0]["hits"]["base"], float)
print(f"{len(runs)} runs, fractions {fracs}, seeds {seeds}; held-out {len(base)} positions; deployed MLP {base.mean():.3f}")
for k, name in ((0, "pass 3"), (1, "mean passes 2-3")):
    print(f"\n{name}:  frac  rows  escape  (sd over seeds)  minus frac 0 [95% over positions]")
    for f in fracs:
        ss = [s for s in seeds if (f, s) in H]
        m = np.array([H[f, s][k] for s in ss]); rows = int(round(f * 574))
        line = f"  {f:5.3f}  {rows:4d}  {m.mean():.3f}  ({m.mean(1).std(ddof=1) if len(ss) > 1 else float('nan'):.3f}, {len(ss)} seeds)"
        z = [s for s in ss if (0.0, s) in H]
        if f > 0 and z:
            d = np.mean([H[f, s][k] - H[0.0, s][k] for s in z], 0)
            line += f"  {d.mean():+.3f} [{d.mean() - 1.96 * d.std(ddof=1) / np.sqrt(len(d)):+.3f}, {d.mean() + 1.96 * d.std(ddof=1) / np.sqrt(len(d)):+.3f}]"
        print(line)
    fs = [f for f in fracs if f > 0]
    if len(fs) >= 2:
        def slope(pos, sds):
            x, y = [], []
            for f in fs:
                for s in sds:
                    if (f, s) in H: x.append(np.log2(f * 574)); y.append(H[f, s][k][pos].mean())
            return np.polyfit(x, y, 1)[0]
        n = len(base); rng = np.random.default_rng(0)
        b = [slope(rng.integers(0, n, n), list(rng.choice(seeds, len(seeds)))) for _ in range(2000)]
        print(f"  gain per doubling of training rows: {slope(np.arange(n), seeds):+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]")
