"""A window-only fovea_train.py model (--parts none: net1's inputs, 256-128) as a net1 file (agents.mcts.standard.load_net
reads it), checked: on reference-set positions the play-time path (board -> nb_net_input -> nb_net_forward) gives the
torch model's move probabilities on the stored windows (max difference printed; exits 1 above 1e-4).

    python export_net1.py MODEL.pt OUT.npz
"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import score_v2 as V  # noqa: E402
from agents.mcts.optimized import nb_net_forward, nb_net_input  # noqa: E402
from agents.mcts.standard import load_net  # noqa: E402
from agents.mcts.train import train as T  # noqa: E402


def main():
    pt, out = sys.argv[1], sys.argv[2]
    d = torch.load(pt, map_location="cpu")
    assert list(d["parts"]) == [] and list(d["hidden"]) == [256, 128], (d["parts"], d["hidden"])
    n, p, v = d["net"], d["pol"], d["vh"]
    arrays = dict(w0=n["0.weight"].numpy().T, b0=n["0.bias"].numpy(), w1=n["2.weight"].numpy().T,
                  b1=n["2.bias"].numpy(), wp=p["weight"].numpy().T, bp=p["bias"].numpy(),
                  wv=v["weight"].numpy().T, bv=v["bias"].numpy())
    np.savez(out, crop=15, **{k: np.ascontiguousarray(a, np.float32) for k, a in arrays.items()})
    crop, weights = load_net(out)
    body = torch.nn.Sequential(torch.nn.Linear(676, 256), torch.nn.ReLU(), torch.nn.Linear(256, 128), torch.nn.ReLU())
    body.load_state_dict(n)
    pol = torch.nn.Linear(128, 3)
    pol.load_state_dict(p)                        # the trained modules themselves, not the exported arrays
    pos = V.positions("B")
    worst = 0.0
    for j in range(0, len(pos["turn"]), 5):
        i = int(pos["rider"][j])
        x = nb_net_input(pos["board"][j].astype(np.uint8), pos["heads"][j].astype(np.int32),
                         pos["heading"][j].astype(np.int8), pos["alive"][j].astype(np.bool_), i, crop)
        ours, _ = nb_net_forward(weights, x)
        w = T._crop(pos["window"][j:j + 1], 15).reshape(1, -1).astype(np.float32)
        xt = torch.as_tensor(np.concatenate([w, [[pos["alive_count"][j] / 17.0]]], 1), dtype=torch.float32)
        with torch.no_grad():
            theirs = torch.softmax(pol(body(xt)), 1)[0].numpy()
        worst = max(worst, float(np.abs(ours - theirs).max()))
    print(f"{out}: max |p_play - p_torch| over {len(range(0, len(pos['turn']), 5))} positions {worst:.2e}")
    sys.exit(0 if worst < 1e-4 else 1)


if __name__ == "__main__":
    main()
