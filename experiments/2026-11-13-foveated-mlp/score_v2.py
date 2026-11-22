"""Score nets on reference set v2 (13 Nov, Tiago: a move is fine unless shown worse). Per position, two independent
51,200-iteration searches give each move's visits and value. A move PASSES when its value (mean of the two searches) is
not below the best move's by more than z times the combined uncertainty; a move's uncertainty comes from its visits
(the measured spread between the two searches by visit band); a move either search barely explored (< 50 visits)
fails: the search's own allocation is the evidence against it. REGRET: the best move's value minus the played one's.
Reported on half B (half A chose the checkpoints), hard / random positions, at z = 1, 2, 3.

    python score_v2.py NAME=SPEC ...     SPEC: a window net .npz | fovea:<.pt>[:<layout>] | cnn:<.pt>
"""
import glob, os, sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "fovea"))
import score_nets as S  # noqa: E402
from agents.mcts.standard import load_net  # noqa: E402

BANDS = ((50, 500, 0.081), (500, 5000, 0.060), (5000, 10 ** 12, 0.017))   # sd of the two searches' difference


def sd_diff(n):
    out = np.full(n.shape, np.nan)
    for lo, hi, sd in BANDS:
        out[(n >= lo) & (n < hi)] = sd
    return out


def positions(half):
    files = sorted(f for f in glob.glob(str(HERE / "refset" / "*.npz")) if not f.endswith(".tmp.npz"))
    files = files[0 if half == "A" else 1::2] if half in ("A", "B") else files
    keys = ("turn", "rider", "set", "board", "heads", "heading", "alive", "window", "alive_count")
    parts = [{k: np.load(f)[k] for k in keys} for f in files]
    v2 = [np.load(HERE / "refset_v2" / Path(f).name) for f in files]
    p = {k: np.concatenate([q[k] for q in parts]) for k in keys}
    p["v2_visits"] = np.concatenate([d["visits"] for d in v2]).astype(float)       # (n, 2, 3)
    p["v2_value"] = np.concatenate([d["value"] for d in v2])
    p["game"] = np.concatenate([np.full(len(q["turn"]), n) for n, q in enumerate(parts)])
    w = p["window"]; c = w.shape[-1] // 2
    p["legal"] = np.stack([w[:, 0, c - 1, c] == 0, w[:, 0, c, c - 1] == 0, w[:, 0, c, c + 1] == 0], 1)
    return p


def judge(p, pick, z):
    """(pass, regret) per position for the moves picked."""
    vis, val = p["v2_visits"], p["v2_value"]
    nmin = vis.min(1)                                      # (n, 3): fewer visits of the two searches
    q = np.nanmean(val, 1)                                 # (n, 3)
    explored = nmin >= 50
    qx = np.where(explored, q, -np.inf)
    best = qx.argmax(1)
    rows = np.arange(len(pick))
    sd = sd_diff(nmin) / 2                                 # the mean of two searches
    tol = z * np.sqrt(sd[rows, pick] ** 2 + sd[rows, best] ** 2)
    ok = explored[rows, pick] & (q[rows, pick] >= q[rows, best] - np.nan_to_num(tol, nan=np.inf))
    qmin = np.nanmin(np.where(explored, q, np.nan), 1)
    played = np.where(explored[rows, pick], q[rows, pick], qmin)
    return ok, np.maximum(0, q[rows, best] - played)


def picks(spec, p):
    if spec.endswith(".npz"):
        lg = S.window_scores(load_net(spec), p["window"], p["alive_count"])
    elif spec.startswith("fovea:"):
        parts = spec.split(":")
        path, layout = parts[1], (parts[2] if len(parts) > 2 else "fovea")
        os.environ["FOVEA_LAYOUT"] = layout
        import importlib, fovea, fovea_train
        importlib.reload(fovea); importlib.reload(fovea_train)
        d = torch.load(path, map_location="cpu")
        x = torch.as_tensor(fovea_train.ref_inputs(p, d["parts"]))
        layers, width = [], x.shape[1]
        for h in d["hidden"]:
            layers += [torch.nn.Linear(width, h), torch.nn.ReLU()]
            width = h
        net, pol = torch.nn.Sequential(*layers), torch.nn.Linear(width, 3)
        net.load_state_dict(d["net"]); pol.load_state_dict(d["pol"])
        with torch.no_grad():
            lg = pol(net(x)).numpy()
    elif spec.startswith("cnn:"):
        import cnn_train as C
        m = C.CNN(32); m.load_state_dict(torch.load(spec[4:], map_location="cpu")); m.eval()
        with torch.no_grad():
            lg = m(torch.as_tensor(p["window"], dtype=torch.float32),
                   torch.as_tensor(p["alive_count"] / 17.0, dtype=torch.float32))[0].numpy()
    else:
        raise SystemExit(f"unknown spec {spec}")
    return np.where(p["legal"], lg, -1e9).argmax(1)


def main():
    p = positions("B")
    print(f"reference set v2, half B: {len(p['turn'])} positions ({int((p['set'] == 'hard').sum())} hard, "
          f"{int((p['set'] == 'random').sum())} random). pass at z = 1 / 2 / 3 · mean regret")
    for spec in sys.argv[1:]:
        name, s = spec.split("=", 1)
        pk = picks(s, p)
        line = f"  {name:26s}"
        for st in ("hard", "random"):
            m = p["set"] == st
            r = [judge(p, pk, z) for z in (1, 2, 3)]
            line += f"  {st}: " + " / ".join(f"{ok[m].mean():.3f}" for ok, _ in r) + f" · {r[1][1][m].mean():.4f}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
