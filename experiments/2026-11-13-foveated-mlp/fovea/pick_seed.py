"""Of several window-only models (fovea_train.py --parts none), the one whose own move passes most often on reference
set v2 half A (score_v2.judge, z = 2), so half B stays unseen for the decision; prints its path last.

    python pick_seed.py MODEL.pt ...
"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import score_v2 as V  # noqa: E402
from agents.mcts.train import train as T  # noqa: E402


def main():
    pos = V.positions("A")
    w = T._crop(pos["window"], 15).reshape(len(pos["turn"]), -1).astype(np.float32)
    x = torch.as_tensor(np.concatenate([w, (pos["alive_count"] / 17.0)[:, None]], 1), dtype=torch.float32)
    best = None
    for path in sys.argv[1:]:
        d = torch.load(path, map_location="cpu")
        body = torch.nn.Sequential(torch.nn.Linear(676, 256), torch.nn.ReLU(), torch.nn.Linear(256, 128),
                                   torch.nn.ReLU())
        body.load_state_dict(d["net"])
        pol = torch.nn.Linear(128, 3)
        pol.load_state_dict(d["pol"])
        with torch.no_grad():
            lg = pol(body(x)).numpy()
        pick = np.where(pos["legal"], lg, -1e9).argmax(1)
        ok, reg = V.judge(pos, pick, 2)
        print(f"{Path(path).name}: half A pass {ok.mean():.3f} regret {reg.mean():.4f}", flush=True)
        if best is None or ok.mean() > best[0]:
            best = (ok.mean(), path)
    print(best[1])


if __name__ == "__main__":
    main()
