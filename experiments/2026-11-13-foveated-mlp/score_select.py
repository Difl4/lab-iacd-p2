"""Score a training run on the reference set without tuning on its own test: every checkpoint (model_<seen>.pt) of the
run scored on half A of the reference set (alternate game files), the best by the mean of the hard and random
agreement chosen, and that one reported on half B next to the window nets given. Runs of curve_board.py and of
own/own_board.py (whose nets take today's leaf value as an input when residual).

    python score_select.py REFSET RUN_DIR [NAME=WINDOW.npz ...]
"""
import glob, json, os, re, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "wbcode"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "own"))
import score_nets as S  # noqa: E402
import train as W  # noqa: E402
from agents.mcts.standard import load_net  # noqa: E402
from tron.optimized.batch import TRAILS  # noqa: E402


def load_positions(refset, half):
    files = sorted(f for f in glob.glob(refset + "/*.npz") if not f.endswith(".tmp.npz"))[0 if half == "A" else 1::2]
    keys = ("turn", "rider", "set", "board", "heads", "heading", "alive", "window", "alive_count", "reference",
            "refs_agree")
    parts = [{k: np.load(f)[k] for k in keys} for f in files]
    p = {k: np.concatenate([q[k] for q in parts]) for k in keys}
    p["game"] = np.concatenate([np.full(len(q["turn"]), n) for n, q in enumerate(parts)])
    w = p["window"]
    c = w.shape[-1] // 2
    p["legal"] = np.stack([w[:, TRAILS, c - 1, c] == 0, w[:, TRAILS, c, c - 1] == 0, w[:, TRAILS, c, c + 1] == 0], 1)
    keep = p["refs_agree"]
    return {k: v[keep] for k, v in p.items()}


def run_scorer(run):
    args = json.load(open(Path(run) / "result.json"))["args"]
    W.RADIUS, W.FAR_WEIGHT = args.get("radius", 0) or 0, args.get("far_weight", 1.0)
    W.NORM = args.get("norm", False)
    own_run = "own" in args and "value_h" in args
    if own_run:
        import own_board as O
        model = O.Net(args.get("hidden", 256), args.get("own", 0) > 0, args.get("residual", False), args.get("norm", False))
    else:
        model = W.Net(args.get("hidden", 256), args.get("act", "relu"))

    def logits(state, p):
        model.load_state_dict(torch.load(state, map_location="cpu"), strict=False)
        model.eval()
        out = []
        for k in range(len(p["turn"])):
            f = S.board_features(p["board"][k], p["heads"][k], p["heading"][k], p["alive"][k], int(p["rider"][k]))
            if W.RADIUS:
                cell = f % (W.N * W.N)
                f = f[(np.abs(cell // W.N - W.N // 2) <= W.RADIUS) & (np.abs(cell % W.N - W.N // 2) <= W.RADIUS)]
            with torch.no_grad():
                idx, off, w = torch.as_tensor(f), torch.tensor([0]), torch.as_tensor(W.weights(f))
                if args.get("per_cell"):
                    w = w * 1000.0 / max(1, len(f))
                if own_run:
                    terr = torch.tensor([p["terr"][k]], dtype=torch.float32)
                    lg, _, _ = model(idx, off, w, terr)
                else:
                    lg, _ = model(idx, off, w)
            out.append(lg[0].numpy())
        return np.array(out)
    return logits, own_run


def agreement(logits, p):
    hit = np.where(p["legal"], logits, -1e9).argmax(1) == p["reference"]
    return {s: float(hit[p["set"] == s].mean()) for s in ("hard", "random")}, hit


def main():
    refset, run = sys.argv[1], sys.argv[2]
    logits_of, own_run = run_scorer(run)
    halves = {h: load_positions(refset, h) for h in ("A", "B")}
    if own_run:
        from agents.mcts.optimized import nb_leaf_value
        for p in halves.values():
            p["terr"] = np.array([nb_leaf_value(p["board"][k], p["heads"][k], p["alive"][k], p["alive"][k],
                                                int(p["rider"][k]), int(p["alive"][k].sum())) for k in range(len(p["turn"]))],
                                 np.float32)
    ckpts = sorted(glob.glob(f"{run}/model_*.pt"), key=lambda f: int(re.search(r"model_(\d+)", f).group(1)))
    hist = json.load(open(Path(run) / "result.json")).get("history", [])
    views = [(h[0], h[1]) for h in hist[1:] if isinstance(h, list) and len(h) == 3]   # (samples, view) after the start
    sweep = any(v > 64 for _, v in views)                 # sweeps log cells in view, rings log the radius (0: all)
    whole = [n for n, v in views if (v == W.N * W.N if sweep else v == 0)]
    if views and any((v != W.N * W.N) if sweep else (v != 0) for _, v in views):
        start = min(whole) if whole else float("inf")
        ckpts = [c for c in ckpts if int(re.search(r"model_(\d+)", c).group(1)) >= start]   # growth: whole view only
        print(f"growth run ({'sweep' if sweep else 'rings'}): checkpoints from {start} samples on (the whole board in view)")
    if not ckpts:
        ckpts = [f"{run}/model.pt"]
    rows = []
    for ck in ckpts:
        a, _ = agreement(logits_of(ck, halves["A"]), halves["A"])
        rows.append(((a["hard"] + a["random"]) / 2, ck, a))
    best = max(rows)
    print(f"{run}: {len(ckpts)} checkpoints scored on half A; best {Path(best[1]).name}: hard {best[2]['hard']:.3f} "
          f"random {best[2]['random']:.3f}")
    pB = halves["B"]
    res, hit = agreement(logits_of(best[1], pB), pB)
    print(f"half B ({len(pB['turn'])} positions: {int((pB['set'] == 'hard').sum())} hard, "
          f"{int((pB['set'] == 'random').sum())} random):")
    print(f"  {Path(run).name:28s} hard {res['hard']:.3f}  random {res['random']:.3f}")
    for spec in sys.argv[3:]:
        name, path = spec.split("=", 1)
        r, h2 = agreement(S.window_scores(load_net(path), pB["window"], pB["alive_count"]), pB)
        line = f"  {name:28s} hard {r['hard']:.3f}  random {r['random']:.3f}"
        for s in ("hard", "random"):
            m = pB["set"] == s
            d = hit[m].astype(float) - h2[m]
            g = pB["game"][m]
            ids = np.unique(g)
            rng = np.random.default_rng(0)
            sums = np.array([d[g == x].sum() for x in ids]); cnt = np.array([(g == x).sum() for x in ids])
            boot = [sums[b].sum() / cnt[b].sum() for b in (rng.integers(0, len(ids), len(ids)) for _ in range(2000))]
            line += f"   run − {name} on {s}: {d.mean():+.3f} [{np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}]"
        print(line)
    json.dump({"run": run, "best_checkpoint": best[1], "half_A": best[2], "half_B": res},
              open(Path(run) / "refset_score.json", "w"), indent=1)


if __name__ == "__main__":
    main()
