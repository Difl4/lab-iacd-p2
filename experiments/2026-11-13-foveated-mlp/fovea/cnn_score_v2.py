"""The window CNN (cnn_train.py .pt) scored on reference set v2 half B: pass at z = 2 and regret, on all and on
decisive positions (as rcnn_train.py reports).

    python cnn_score_v2.py MODEL.pt [--width 32]
"""
import argparse, sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import cnn_train as C  # noqa: E402
import score_v2 as V  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--width", type=int, default=32)
a = ap.parse_args()
model = C.CNN(a.width)
model.load_state_dict(torch.load(a.model, map_location="cpu"))
model.eval()
p = V.positions("B")
n = len(p["turn"])
fails = np.zeros(p["legal"].shape, bool)
for m in range(3):
    ok, _ = V.judge(p, np.full(n, m), 2)
    fails[:, m] = p["legal"][:, m] & ~ok
dec = fails.any(1)
with torch.no_grad():
    lg = model(torch.as_tensor(p["window"], dtype=torch.float32), torch.as_tensor(p["alive_count"] / 17.0, dtype=torch.float32))[0].numpy()
ok, reg = V.judge(p, np.where(p["legal"], lg, -1e9).argmax(1), 2)
print(f"{Path(a.model).name}: decisive pass {ok[dec].mean():.3f} (n {dec.sum()}) regret {reg[dec].mean():.4f} | "
      f"hard {ok[p['set'] == 'hard'].mean():.3f} random {ok[p['set'] == 'random'].mean():.3f} all {ok.mean():.3f}")
