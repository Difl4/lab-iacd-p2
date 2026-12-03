"""Mean rank of each agent, and per game the difference (mm_brs_fast's mean rank - mm_brs_chambers's, positive = the
chambers finished ahead), with a 95% interval that resamples games.

    python experiments/2026-12-02-mm-chambers/report.py
"""

import json
from pathlib import Path

import numpy as np

games = [json.loads(f.read_text()) for f in sorted((Path(__file__).parent / "results").glob("seed_*.json"))]
ranks = {a: [np.mean([s["rank"] for s, n in zip(g["seats"], g["names"]) if n == a]) for g in games]
         for a in ("mm_brs_chambers", "mm_brs_fast")}
diff = np.array(ranks["mm_brs_fast"]) - np.array(ranks["mm_brs_chambers"])
boot = diff[np.random.default_rng(0).integers(0, len(diff), (5000, len(diff)))].mean(axis=1)
for a, r in ranks.items():
    print(f"{a:<16} mean rank {np.mean(r):.2f}")
print(f"difference {diff.mean():+.2f} [{np.percentile(boot, 2.5):+.2f}; {np.percentile(boot, 97.5):+.2f}] "
      f"in {len(diff)} games, ahead/behind/level {(diff > 0).sum()}/{(diff < 0).sum()}/{(diff == 0).sum()}, "
      f"slowest call {max(g['slowest'] for g in games):.2f} s")
