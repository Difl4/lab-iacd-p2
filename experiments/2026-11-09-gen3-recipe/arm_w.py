"""Arm W: arm A's settings, but per game 0-8 weak riders (count drawn from the seed) at budgets 5-100.
    python arm_w.py FIRST STOP OUT NET --workers 14 [extra generate args]"""
import subprocess, sys
from collections import defaultdict
import numpy as np
first, stop, out, net = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
workers = sys.argv[sys.argv.index("--workers") + 1]
extra = [a for i, a in enumerate(sys.argv[5:]) if a != "--workers" and sys.argv[5:][i - 1] != "--workers"] if len(sys.argv) > 5 else []
groups = defaultdict(list)
for s in range(first, stop):
    groups[int(np.random.default_rng([s, 0x7EA]).integers(0, 9))].append(s)
from concurrent.futures import ThreadPoolExecutor


def run(job):
    s, k = job
    weak = ["--budgets", "5", "100", "--weak", str(k)] if k else []
    print(f"seed {s}: {k} weak riders", flush=True)
    subprocess.run([sys.executable, "-m", "agents.mcts.train.generate", "--seeds", str(s), str(s + 1), "--out", out,
                    "--iterations", "800", "--net", net, "--opponents", "7", "--workers", "1", *weak, *extra], check=True)


with ThreadPoolExecutor(int(workers)) as ex:          # one game per process,  at a time
    list(ex.map(run, [(s, k) for k, seeds in groups.items() for s in seeds]))
