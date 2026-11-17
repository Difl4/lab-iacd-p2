"""Target tuning (run4): several nets trained in ONE process on IDENTICAL batches, differing only in their training
targets, so a head-to-head between two of them at the same version measures the targets alone. One CUDA context
(the GPU holds one trainer's activations, not one per variant). Variants (name=spec, comma-separated):
  visits            visit-count policy, plain outcome value (the main loop's targets: the control)
  q:TAU             softmax((q - max q) / TAU) over moves with >= --min-visits visits
  rpo               Grill et al. 2020 (train.rpo_target)
  vmix:W            visits policy, value = (1 - W) outcome + W the search's root value
Options after ';' (e.g. "visits;lr=3e-4", "visits;seed=1", "visits;surprise"):
  lr=X              this variant's learning rate (default --lr)
  seed=K            initial weights from seed K (default 0: every variant starts identical); a control with another
                    seed measures how much two identical trainings differ by chance. With --init the weights are the
                    init net's for every variant, and seed=K instead gives the variant its own batch stream (rng K)
  ema=D             publish an exponential moving average of the weights (decay D per step; batch-norm statistics
                    copied from the live net) instead of the live weights
  c=C;blocks=B;gpool=0|1   this variant's net shape (default the run's)
  arch=ms;c=C;depth=D / arch=dil;c=C   another trunk (net.MSNet, net.DilNet)
  fut=W             the future-position head (net.FUT horizons; train.fut_target) with loss weight W
  own=W             the ownership head (KataGo's auxiliary target, train.ownership) with loss weight W
  surprise          KataGo's policy-surprise weighting: each row's policy loss weighted 1/2 + 1/2 KL(target || net
                    prior) / mean KL of the batch, so the positions where the search disagreed with the net count more
--init NET warm-starts every variant from NET (as the loop does; a new head, e.g. own=, starts fresh) and paces on
new games only: the rows already in the window count as trained.
Each variant writes OUT/<name>/nets/vNNNN.pt every --publish steps and OUT/<name>/train.log. Pacing as train.py
(at most --reuse samples per sample generated).

    python train_multi.py OUT DIR [DIR ...] --variants ctrl=visits,q05=q:0.05,rpo=rpo --gpool
"""
import argparse, copy, json, time
from pathlib import Path

import numpy as np
import torch

import train as T
from net import AZNet, make_net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("dirs", nargs="+")
    ap.add_argument("--variants", required=True)
    ap.add_argument("--channels", type=int, default=32); ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--gpool", action="store_true")
    ap.add_argument("--min-visits", type=int, default=10); ap.add_argument("--c-puct", type=float, default=1.25)
    ap.add_argument("--batch", type=int, default=256); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--window", type=int, default=20000); ap.add_argument("--reuse", type=float, default=4.0)
    ap.add_argument("--publish", type=int, default=500); ap.add_argument("--min-games", type=int, default=64)
    ap.add_argument("--hours", type=float, default=48); ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--init", default=None)
    ap.add_argument("--min-seed", type=int, default=0)        # only games with seed >= this (e.g. one teacher's games)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    V = []
    init = torch.load(a.init, map_location=dev, weights_only=False) if a.init else None
    for item in a.variants.split(","):
        name, spec = item.split("=", 1)
        spec, *opts = spec.split(";")
        kind, _, arg = spec.partition(":")
        assert kind in ("visits", "q", "rpo", "vmix"), spec
        o = dict(x.split("=") if "=" in x else (x, "1") for x in opts)
        assert set(o) <= {"lr", "seed", "surprise", "c", "blocks", "gpool", "own", "ema", "arch", "depth", "fut"}, opts
        torch.manual_seed(int(o.get("seed", 0)))               # the same initial weights for every variant unless seed=
        if o.get("arch", "res") == "res":
            net = AZNet(int(o.get("c", a.channels)), int(o.get("blocks", a.blocks)),
                        bool(int(o.get("gpool", int(a.gpool)))), own=float(o.get("own", 0)) > 0,
                        fut=float(o.get("fut", 0)) > 0).to(dev)
        else:                                                  # arch=ms (c, depth) or arch=dil (c): net.make_net
            cfg = dict(arch=o["arch"], c=int(o.get("c", a.channels)), own=float(o.get("own", 0)) > 0,
                       fut=float(o.get("fut", 0)) > 0)
            if o["arch"] == "ms":
                cfg["depth"] = int(o.get("depth", 1))
            net = make_net(cfg).to(dev)
        if init is not None:                                   # the init net's trunk (any arch); heads per variant
            assert not {"c", "blocks", "gpool", "arch", "depth"} & set(o), "a warm start keeps the init net's shape"
            cfg = {k: v for k, v in init.get("cfg", {}).items() if k not in ("own", "fut")}
            if cfg:
                net = make_net(dict(cfg, own=float(o.get("own", 0)) > 0, fut=float(o.get("fut", 0)) > 0)).to(dev)
            head = lambda k: k.split(".")[-2] in ("own", "fut")          # noqa: E731
            st = {k: w for k, w in init["state"].items() if float(o.get("own", 0)) > 0 or k.split(".")[-2] != "own"}
            missing, unexpected = net.load_state_dict(st, strict=False)
            assert not unexpected and all(head(k) for k in missing), (missing, unexpected)
        (out / name / "nets").mkdir(parents=True, exist_ok=True)
        V.append(dict(name=name, kind=kind, arg=float(arg) if arg else 0.0, net=net, surprise="surprise" in o, own=float(o.get("own", 0)),
                      fut=float(o.get("fut", 0)),
                      opt=torch.optim.AdamW(net.parameters(), lr=float(o.get("lr", a.lr)), weight_decay=1e-4),
                      log=open(out / name / "train.log", "a"), last={},
                      ema=float(o["ema"]) if "ema" in o else 0.0, avg=copy.deepcopy(net) if "ema" in o else None,
                      rng=np.random.default_rng(int(o["seed"])) if init is not None and "seed" in o else None))
    buf, rng = T.Buffer(a.dirs, a.window, a.min_seed), np.random.default_rng(0)
    t0, trained, step = time.time(), 0, 0
    if init is not None:                                       # the init net has learned the window's games already
        buf.refresh(); trained = a.reuse * buf.total_rows
    while time.time() - t0 < a.hours * 3600 and (not a.steps or step < a.steps):
        buf.refresh()
        if len(buf.games) < a.min_games or (not a.steps and trained > a.reuse * buf.total_rows):
            time.sleep(5); continue
        items = buf.sample(a.batch, rng)
        own = any(v["own"] > 0 for v in V); fut = any(v["fut"] > 0 for v in V)
        shared = T.to_batch(items, dev, rng, None, own=own, fut=fut)    # one batch (and mirroring) for all but own-stream variants
        for v in V:
            if v["rng"] is None:
                b, its = shared, items
            else:
                its = buf.sample(a.batch, v["rng"]); b = T.to_batch(its, dev, v["rng"], None, own=own, fut=fut)
            x, pol_v, val_z, full, nv, qv = b[:6]
            v["net"].train()
            outs = v["net"](x, with_own=v["own"] > 0, with_fut=v["fut"] > 0)
            logits, val = outs[:2]; lo = lf = torch.zeros((), device=dev)
            if v["own"] > 0:
                lo = torch.nn.functional.cross_entropy(outs[2], b[6])
            if v["fut"] > 0:                                   # future position: CE over the frame cells per horizon
                fl = outs[-1].flatten(2); ft = b[-1]; terms = []
                for kk in range(ft.shape[1]):
                    if (ft[:, kk] >= 0).any():
                        terms.append(torch.nn.functional.cross_entropy(fl[:, kk], ft[:, kk], ignore_index=-1))
                lf = torch.stack(terms).mean() if terms else lf
            if v["kind"] == "visits" or v["kind"] == "vmix":
                pol = pol_v
            elif v["kind"] == "rpo":
                pol = T.rpo_target(torch.softmax(logits.detach().float(), 1), qv, nv, pol_v, a.c_puct)
            else:                                              # q:TAU, from the batch's (mirrored) q and visits
                ok = torch.isfinite(qv) & (nv >= a.min_visits)
                use = ok.sum(1) >= 2
                qz = torch.where(ok, qv, torch.full_like(qv, -1e9))
                z = torch.where(ok, (qz - qz.amax(1, keepdim=True)) / v["arg"], torch.full_like(qv, -1e9))
                pol = torch.where(use[:, None], torch.softmax(z, 1), pol_v)
            target_v = val_z
            if v["kind"] == "vmix":
                sv = torch.as_tensor(np.array([g["searchv"][t, i] if "searchv" in g else np.nan for g, t, i in its],
                                              np.float32), device=dev)
                ok = torch.isfinite(sv)
                target_v = torch.where(ok, (1 - v["arg"]) * val_z + v["arg"] * sv.clamp(0, 1), val_z)
            ce = -(pol * torch.log_softmax(logits, 1)).sum(1)
            w = full
            if v["surprise"]:
                with torch.no_grad():
                    prior = torch.softmax(logits.float(), 1).clamp(min=1e-9)
                    kl = (pol * (torch.log(pol.clamp(min=1e-9)) - torch.log(prior))).sum(1).clamp(min=0)
                    m = (kl * full).sum() / full.sum().clamp(min=1)
                    w = full * (0.5 + 0.5 * kl / m.clamp(min=1e-9))
            lp = (ce * w).sum() / full.sum().clamp(min=1)
            lv = ((val - target_v) ** 2).mean()
            v["opt"].zero_grad(); (lp + lv + v["own"] * lo + v["fut"] * lf).backward(); v["opt"].step()
            if v["avg"] is not None:
                with torch.no_grad():
                    for pa, pn in zip(v["avg"].parameters(), v["net"].parameters()):
                        pa.mul_(v["ema"]).add_(pn, alpha=1 - v["ema"])
                    for ba, bn in zip(v["avg"].buffers(), v["net"].buffers()):
                        ba.copy_(bn)
            L = v["last"]
            v["last"] = {k: L.get(k, x_.item()) * .99 + x_.item() * .01 for k, x_ in (("lp", lp), ("lv", lv), ("lo", lo), ("lf", lf))}
        step += 1; trained += a.batch
        if step % a.publish == 0:
            for v in V:
                d = {"cfg": v["net"].cfg, "state": (v["net"] if v["avg"] is None else v["avg"]).state_dict(), "step": step, "version": step // a.publish,
                     "variant": v["name"]}
                torch.save(d, out / v["name"] / "nets" / f"v{step // a.publish:04d}.pt")
                r = {"version": step // a.publish, "step": step, "games": len(buf.seen), "policy_ce": round(v["last"]["lp"], 4),
                     "value_mse": round(v["last"]["lv"], 4), "own_ce": round(v["last"]["lo"], 4), "fut_ce": round(v["last"]["lf"], 4), "seconds": round(time.time() - t0)}
                v["log"].write(json.dumps(r) + "\n"); v["log"].flush()
            print(json.dumps({"step": step, "games": len(buf.seen), "seconds": round(time.time() - t0)}), flush=True)


if __name__ == "__main__":
    main()
