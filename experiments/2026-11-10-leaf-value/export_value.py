"""Train the two leaf values the search can use and write them as weights files (agents/mcts/value.load_value):

    python export_value.py DATA.npz [--epochs 8]     # DATA: dataset.py's facts
    python export_value.py LOCAL.npz --only value_plugs_local   # relocal.py's facts: the local plugs value

value_basic.npz (the territory pass's numbers) and value_plugs.npz (+ our territory's edges and one-cell plugs), into
agents/mcts/weights/. Trained on the training games only, as fit.py, so its held-out scores describe these files;
each file is checked against the trained net on held-out positions through the search's own forward pass.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from agents.mcts.value import BASIC, PLUGS, load_value, value_forward  # noqa: E402
from fit import Correction, predict, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--only", choices=("value_basic", "value_plugs", "value_plugs_local"), default=None)
    a = ap.parse_args()
    d = np.load(a.data)
    f, y, test = d["features"].astype(np.float64), d["target"], d["test"]
    tr = ~test
    lv = f[:, 0]
    ca, cb = np.polyfit(lv[tr], y[tr], 1)
    cal = np.clip(ca * lv + cb, 0, 1).astype(np.float32)
    radius = int(d["plug_radius"]) if "plug_radius" in d.files else 0
    todo = (("value_basic", BASIC), ("value_plugs", PLUGS), ("value_plugs_local", PLUGS))
    wanted = a.only or ("value_plugs_local" if radius else None)    # local facts make only the local value
    for name, cols in todo:
        if (wanted and name != wanted) or (not wanted and name == "value_plugs_local"):
            continue
        mu, sd = f[tr, :cols].mean(0), f[tr, :cols].std(0) + 1e-6
        fx = torch.as_tensor(((f[:, :cols] - mu) / sd).astype(np.float32))
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        x = lambda idx: fx[torch.as_tensor(idx)].to(dev)                      # noqa: E731
        model = train(Correction(cols, 0), x, np.flatnonzero(tr), torch.as_tensor(cal), torch.as_tensor(y), a.epochs)
        model = model.cpu().eval()
        ten = np.flatnonzero(test)
        p = predict(model.to(dev), x, ten, torch.as_tensor(cal))
        print(f"{name}: held-out error {np.mean((p - y[test]) ** 2):.4f} (calibrated territory "
              f"{np.mean((cal[test] - y[test]) ** 2):.4f})")
        lin = [m for m in model.cpu().modules() if isinstance(m, torch.nn.Linear)]
        out = REPO / "agents" / "mcts" / "weights" / f"{name}.npz"
        np.savez(out, mu=mu, sd=sd, cal=np.array([ca, cb]), radius=np.array(float(radius)),
                 **{f"w{k + 1}": l.weight.detach().numpy().T.astype(np.float32) for k, l in enumerate(lin)},
                 **{f"b{k + 1}": l.bias.detach().numpy().astype(np.float32) for k, l in enumerate(lin)})
        w = load_value(out)
        rows = ten[:: max(1, len(ten) // 2000)]
        ours = np.array([value_forward(w, f[i, :cols]) for i in rows])
        print(f"  -> {out.relative_to(REPO)}: search's forward vs trained net, largest difference "
              f"{np.abs(ours - p[np.searchsorted(ten, rows)]).max():.1e} over {len(rows)} positions")


if __name__ == "__main__":
    main()
