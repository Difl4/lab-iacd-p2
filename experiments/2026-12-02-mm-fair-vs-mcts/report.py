"""Mean rank (1 to 16) of mm_brs_fair's 8 seats and the submission's 8, and per game (the submission's mean rank -
mm_brs_fair's), positive = mm_brs_fair ahead, with a 95% interval that resamples games.

    python experiments/2026-12-02-mm-fair-vs-mcts/report.py
"""

import json
from pathlib import Path

import numpy as np

games = [json.loads(f.read_text()) for f in sorted((Path(__file__).parent / "results").glob("seed_*.json"))]
rows = [[(spec, seat) for spec, seat in zip(g["lineup"], g["results"][0])] for g in games]
means = {}
for name, spec in (("mm_brs_fair", "agents.mm_brs_fair.play:play"), ("submission", "play:play")):
    mine = [[s for x, s in row if x == spec] for row in rows]
    means[name] = np.array([np.mean([s["rank"] for s in m]) for m in mine])
    flat = [s for m in mine for s in m]
    print(f"{name:<12} mean rank {means[name].mean():.2f}, wins {sum(s['rank'] == 1 for s in flat)}, survived (median) "
          f"{np.median([s['survived'] for s in flat]):.0f}, slowest {max(max(s['times']) for s in flat):.2f} s, "
          f"incidents {sum(s['incidents'] for s in flat)}")
diff = means["submission"] - means["mm_brs_fair"]
boot = diff[np.random.default_rng(0).integers(0, len(diff), (5000, len(diff)))].mean(axis=1)
print(f"difference {diff.mean():+.2f} [{np.percentile(boot, 2.5):+.2f}; {np.percentile(boot, 97.5):+.2f}], {len(diff)} games, "
      f"ahead/behind/level {(diff > 0).sum()}/{(diff < 0).sum()}/{(diff == 0).sum()}")
