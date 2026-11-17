"""The whole-board net's top move against the tournament agent's on the window-size experiment's 150 positions
(`../2026-11-10-window-size/results/reference.jsonl`: net1, 8 trees x 4000 iterations, 2 runs). Same measure as
compare.py there (net1 84.0%, N1V_new 88.0%). The positions' games are held out of this net's training.

    python compare_ref.py RUN_DIR [...]
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train import Games, Net  # noqa: E402

MOVES = ("forward", "left", "right")


def main():
    ref = [json.loads(line) for line in open(HERE.parent / "2026-11-10-window-size" / "results" / "reference.jsonl")]
    ids = sorted({r["game"] for r in ref})
    games = Games(os.path.expanduser("~/lab-iacd-data/rootcnn/games"), ids)
    pos = {g: k for k, g in enumerate(ids)}
    for run in sys.argv[1:]:
        args = json.load(open(Path(run) / "result.json"))["args"] if (Path(run) / "result.json").exists() else {"hidden": 256}
        import train as T
        T.RADIUS, T.FAR_WEIGHT = args.get("radius", 0), args.get("far_weight", 1.0)
        model = Net(args.get("hidden", 256), args.get("act", "relu"))
        model.load_state_dict(torch.load(Path(run) / "model.pt", map_location="cpu"), strict=False)
        model.eval()
        hit, opening = [], []
        for r in ref:
            f = games.features(pos[r["game"]], r["turn"], r["rider"], 0, False)
            with torch.no_grad():
                logits, _ = model(torch.as_tensor(f), torch.tensor([0]), torch.as_tensor(T.weights(f)))
            target = MOVES.index(max(set(r["moves"]), key=r["moves"].count))
            hit.append(int(logits.argmax()) == target)
            if r["turn"] < 150:
                opening.append(hit[-1])
        rng = np.random.default_rng(0)
        h = np.array(hit, float)
        boots = [h[rng.integers(0, len(h), len(h))].mean() for _ in range(2000)]
        print(f"{run}: agrees with the tournament agent on {h.mean():.3f} [{np.percentile(boots, 2.5):.3f}; "
              f"{np.percentile(boots, 97.5):.3f}] of {len(h)}; turns 0-150: {np.mean(opening):.3f} (n={len(opening)})")


if __name__ == "__main__":
    main()
