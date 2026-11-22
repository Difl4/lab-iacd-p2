"""varied_shards.one reproduces a loop game's stored labels when given the loop's table, tree seed and positions."""
import sys, tempfile
import numpy as np
import varied_shards as V

path = sys.argv[1]
d = np.load(path)
assert not d["obstacles"].any(), "pick a game without obstacles"
full = np.flatnonzero((d["kind"] == 2) & (d["iterations"] == 800))[:40]
pos = list(zip(d["turn"][full], d["rider"][full]))
with tempfile.TemporaryDirectory() as out:
    n = V.one("check", None, int(d["seed"]), d["moves"].astype(np.int32), out, 0, 800, table_path=str(d["straight"]),
              key=int(d["seed"]), positions=pos)
    r = np.load(out + "/check.npz")
order = np.lexsort((d["rider"][full], d["turn"][full]))
same_v = np.array_equal(r["visits"], d["visits"][full][order])
same_q = np.allclose(r["q"], d["q"][full][order], atol=1e-6)
same_w = np.array_equal(r["window"], d["window"][full][order])
same_val = np.allclose(r["value"], d["value"][full][order])
print(f"{n} positions: visits {same_v} q {same_q} window {same_w} value {same_val}")
sys.exit(0 if same_v and same_q and same_w and same_val else 1)
