"""The pilot: can a network judge positions better than the territory score it would replace?

    python -m agents.mcts.train.train --data data/mcts --crop 15 --hidden 64 64

Reads the generator's shards (agents/mcts/train/generate.py), holds out every `test_every`-th game
seed whole, fits a policy + value MLP on the centre crop of the rider's window, and reports on the
held-out games: value error against a constant and against the territory score calibrated on the
training games; agreement with the search's most visited move against the first free move.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn



@dataclass
class Data:
    window: np.ndarray           # (N, 3, crop, crop) uint8
    visits: np.ndarray           # (N, 3)
    value: np.ndarray            # (N,)
    territory: np.ndarray        # (N,)
    scalars: np.ndarray          # (N, S) float32: alive riders / 17[, territory]
    seed: np.ndarray             # (N,) the game each sample came from
    iterations: np.ndarray       # (N,) the search's budget; -1 in files from before budgets were recorded
    kind: np.ndarray             # (N,) generate.WEAK/FAST/FULL with playout caps; -1 in files from before kinds


def _crop(window, crop):
    k = window.shape[-1]
    lo = (k - crop) // 2
    return window[:, :, lo:lo + crop, lo:lo + crop]


def load(folders, crop, test_every=10, target="rank", territory_input=False):
    """`folders`: one folder of shards or several (the pilot and the loop's generations), whose game
    seeds must not repeat. target "rank": the rider's final rank; "search": the root's visit-weighted
    mean value (one label per position, far less noisy). territory_input adds the territory score as
    the last scalar."""
    if isinstance(folders, (str, Path)):
        folders = [folders]
    parts = {True: [], False: []}
    seen = {}
    for path in sorted(p for folder in folders for p in Path(folder).glob("seed_*.npz")):
        seed = int(path.stem.split("_")[1])
        if seed in seen:
            raise ValueError(f"seed {seed} is in {seen[seed].parent} and {path.parent}")
        seen[seed] = path
        with np.load(path) as d:
            n = len(d["value"])
            if n == 0:
                continue
            columns = [d["alive_count"] / 17.0]          # play() is never told the turn
            if territory_input:
                columns.append(d["territory"])
            scalars = np.stack(columns, axis=1).astype(np.float32)
            if target == "search":
                value = ((d["q"] * d["visits"]).sum(1) / np.maximum(1, d["visits"].sum(1))).astype(np.float32)
            else:
                value = d["value"]
            parts[seed % test_every == 0].append(Data(np.ascontiguousarray(_crop(d["window"], crop)),
                                                      d["visits"], value, d["territory"], scalars,
                                                      np.full(n, seed),
                                                      d["iterations"] if "iterations" in d else np.full(n, -1),
                                                      d["kind"] if "kind" in d else np.full(n, -1, np.int8)))
    def cat(items):
        if not items:
            return None
        return Data(*(np.concatenate([getattr(x, f) for x in items]) for f in Data.__dataclass_fields__))
    return cat(parts[False]), cat(parts[True])


class Net(nn.Module):
    def __init__(self, crop, hidden, scalars):
        super().__init__()
        layers, width = [], 3 * crop * crop + scalars
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        self.body = nn.Sequential(*layers)
        self.policy = nn.Linear(width, 3)
        self.value = nn.Linear(width, 1)

    def forward(self, x):
        z = self.body(x)
        return self.policy(z), torch.sigmoid(self.value(z)).squeeze(-1)


def _inputs(data, idx, device):
    w = torch.as_tensor(data.window[idx], device=device).flatten(1).float()
    return torch.cat([w, torch.as_tensor(data.scalars[idx], device=device)], dim=1)


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def policy_mask(data, min_iterations=0):
    """Samples whose visits are a policy label: where the sample says its kind (playout caps), a full search, or a
    fast one searched with at least `min_iterations` > 0; else one searched with at least `min_iterations` (or with
    no budget recorded)."""
    from agents.mcts.train.generate import FAST, FULL
    by_budget = (data.iterations < 0) | (data.iterations >= min_iterations)
    fast_enough = (data.kind == FAST) & (min_iterations > 0) & (data.iterations >= min_iterations)
    return np.where(data.kind >= 0, (data.kind == FULL) | fast_enough, by_budget)


@torch.no_grad()
def load_into(model, path):
    """A net exported by `export` copied into `model`, which must have its shapes: training continues from it."""
    body = [m for m in model.body if isinstance(m, nn.Linear)]
    with np.load(path) as d:
        pairs = [(body[0].weight, d["w0"].T), (body[0].bias, d["b0"]), (body[1].weight, d["w1"].T),
                 (body[1].bias, d["b1"]), (model.policy.weight, d["wp"].T), (model.policy.bias, d["bp"]),
                 (model.value.weight, d["wv"].T), (model.value.bias, d["bv"])]
        for param, array in pairs:
            if tuple(param.shape) != array.shape:
                raise ValueError(f"{path}: a layer of shape {array.shape} where the net has {tuple(param.shape)}")
            param.copy_(torch.as_tensor(np.ascontiguousarray(array), dtype=param.dtype))


def fit(train, hidden=(64, 64), epochs=5, batch=1024, lr=1e-3, seed=0, policy_min_iterations=0, init=None):
    """The value head learns from every sample; the policy head only from `policy_mask` samples. init: an exported
    net to start from (load_into) instead of random weights."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = _device()
    model = Net(train.window.shape[-1], hidden, train.scalars.shape[1])
    if init:
        load_into(model, init)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    target_p = train.visits / np.maximum(1, train.visits.sum(axis=1, keepdims=True))
    use_p = policy_mask(train, policy_min_iterations).astype(np.float32)
    for _ in range(epochs):
        order = rng.permutation(len(train.value))
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            logits, v = model(_inputs(train, idx, device))
            p = torch.as_tensor(target_p[idx], device=device, dtype=torch.float32)
            m = torch.as_tensor(use_p[idx], device=device)
            policy = -((p * torch.log_softmax(logits, dim=1)).sum(1) * m).sum() / m.sum().clamp(min=1)
            loss = policy + ((v - torch.as_tensor(train.value[idx], device=device)) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def export(model, crop, path):
    """The weights as agents.mcts.standard.load_net reads them (two hidden layers, inputs x @ w)."""
    body = [m for m in model.body if isinstance(m, nn.Linear)]
    if len(body) != 2:
        raise ValueError("the play-time forward pass has exactly two hidden layers")
    arrays = {"w0": body[0].weight.T, "b0": body[0].bias, "w1": body[1].weight.T, "b1": body[1].bias,
              "wp": model.policy.weight.T, "bp": model.policy.bias, "wv": model.value.weight.T,
              "bv": model.value.bias}
    np.savez(path, crop=crop, **{k: v.detach().cpu().numpy().astype(np.float32) for k, v in arrays.items()})


@torch.no_grad()
def predict(model, data, batch=8192):
    device = next(model.parameters()).device
    logits, values = [], []
    for start in range(0, len(data.value), batch):
        idx = np.arange(start, min(start + batch, len(data.value)))
        lg, v = model(_inputs(data, idx, device))
        logits.append(lg.cpu().numpy())
        values.append(v.cpu().numpy())
    return np.concatenate(logits), np.concatenate(values)


def _first_free(data):
    """Forward if its cell is free, else left, else right: the move a rule without search plays."""
    k = data.window.shape[-1]
    h = k // 2
    free = np.stack([data.window[:, 0, h - 1, h], data.window[:, 0, h, h - 1], data.window[:, 0, h, h + 1]],
                    axis=1) == 0
    return np.where(free.any(axis=1), free.argmax(axis=1), 0)


def _share(hits):
    return float(hits.mean()) if len(hits) else float("nan")   # no held-out search was strong enough


def evaluate(model, train, test, policy_min_iterations=0):
    """Value on every held-out sample; the policy on those `policy_mask` keeps."""
    logits, v = predict(model, test)
    target = test.visits.argmax(axis=1)
    keep = policy_mask(test, policy_min_iterations)
    a, b = np.polyfit(train.territory, train.value, 1)
    return {
        "samples_train": len(train.value), "samples_test": len(test.value),
        "policy_samples_train": int(policy_mask(train, policy_min_iterations).sum()),
        "policy_samples_test": int(keep.sum()),
        "params": sum(p.numel() for p in model.parameters()),
        "value_mse": float(np.mean((v - test.value) ** 2)),
        "value_mse_constant": float(np.mean((train.value.mean() - test.value) ** 2)),
        "value_mse_territory": float(np.mean((a * test.territory + b - test.value) ** 2)),
        "policy_top1": _share((logits.argmax(axis=1) == target)[keep]),
        "policy_top1_first_free": _share((_first_free(test) == target)[keep]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--crop", type=int, default=15)
    ap.add_argument("--hidden", type=int, nargs="*", default=[64, 64])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--test-every", type=int, default=10)
    ap.add_argument("--target", choices=["rank", "search"], default="rank")
    ap.add_argument("--territory-input", action="store_true")
    ap.add_argument("--policy-min-iterations", type=int, default=0,
                    help="train and score the policy only on searches with at least this budget")
    ap.add_argument("--save", help="export the weights here (agents/mcts/weights/*.npz)")
    a = ap.parse_args()
    train, test = load(a.data, a.crop, a.test_every, a.target, a.territory_input)
    model = fit(train, tuple(a.hidden), a.epochs, policy_min_iterations=a.policy_min_iterations)
    if a.save:
        export(model.cpu(), a.crop, a.save)
    for key, value in evaluate(model, train, test, a.policy_min_iterations).items():
        print(f"{key:>24}: {value:.4f}" if isinstance(value, float) else f"{key:>24}: {value}")


if __name__ == "__main__":
    main()
