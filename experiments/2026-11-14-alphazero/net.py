"""The pilot's net: whole board, fully convolutional (any even board size), in one rider's frame (its head at the
centre, facing up; the torus makes this exact). Planes: trail, my head, the other living riders' heads by heading
relative to mine (4), living riders / 16 (constant). Outputs: policy logits for forward / left / right read off a
1x1 conv map at the three cells the moves enter, and the value: my place among the riders alive now (game.places).
Optional (own=True): KataGo's ownership head, an auxiliary training target only (the search never reads it): every
frame cell's final owner, 3 classes: mine, another rider's, nobody's (train.ownership).
Optional (fut=True): KataGo's future-position head, also training-only: per horizon in FUT (turns ahead), logits over
the frame cells for where this rider's head will be then (train.to_batch's fut target).
"""
import torch
from torch import nn

PLANES = 7
FUT = (4, 16, 64)                                   # the future-position head's horizons, in turns
DRt = torch.tensor([-1, 0, 1, 0]); DCt = torch.tensor([0, 1, 0, -1])


def frames(board, heads, heading, alive, leaf, rider):
    """Inputs (F, PLANES, n, n) for frames (leaf[k], rider[k]); board (L, n, n) uint8, heads (L, R, 2),
    heading (L, R), alive (L, R) bool tensors on one device. Also returns idx (F, n*n): the board cell of each
    frame cell (for tests and the policy cells)."""
    dev = board.device
    L, n, _ = board.shape
    F = len(leaf)
    R = heads.shape[1]
    dr, dc = DRt.to(dev), DCt.to(dev)
    hd = heading[leaf, rider].long()
    right = (hd + 1) % 4
    r0, c0 = heads[leaf, rider, 0].long(), heads[leaf, rider, 1].long()
    ar = torch.arange(n, device=dev)
    f = (n // 2 - ar)[None, :, None]
    s = (ar - n // 2)[None, None, :]
    br = (r0[:, None, None] + f * dr[hd][:, None, None] + s * dr[right][:, None, None]) % n
    bc = (c0[:, None, None] + f * dc[hd][:, None, None] + s * dc[right][:, None, None]) % n
    idx = (br * n + bc).view(F, -1)
    wall = board.view(L, -1)[leaf].gather(1, idx).float()
    x = torch.zeros(F, PLANES, n * n, device=dev)
    x[:, 0] = wall
    x[:, 1, (n // 2) * n + n // 2] = 1.0
    al = alive[leaf]                                    # (F, R)
    for j in range(R):
        ok = al[:, j] & (rider != j)
        if not ok.any():
            continue
        rr = (heads[leaf, j, 0].long() - r0 + n // 2) % n - n // 2
        cc = (heads[leaf, j, 1].long() - c0 + n // 2) % n - n // 2
        fo = rr * dr[hd] + cc * dc[hd]
        so = rr * dr[right] + cc * dc[right]
        cell = ((n // 2 - fo) % n) * n + (n // 2 + so) % n
        rel = (heading[leaf, j].long() - hd) % 4
        b = torch.nonzero(ok).squeeze(1)
        x[b, 2 + rel[b], cell[b]] = 1.0
    x[:, 6] = (al.sum(1).float() / 16.0)[:, None]
    return x.view(F, PLANES, n, n), idx


def move_cells(n):
    """Frame cells entered by forward, left, right."""
    c = n // 2
    return [(c - 1) * n + c, c * n + c - 1, c * n + c + 1]


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a = nn.Conv2d(c, c, 3, padding=1, padding_mode="circular", bias=False); self.na = nn.BatchNorm2d(c)
        self.b = nn.Conv2d(c, c, 3, padding=1, padding_mode="circular", bias=False); self.nb = nn.BatchNorm2d(c)

    def forward(self, x):
        return torch.relu(x + self.nb(self.b(torch.relu(self.na(self.a(x))))))


class GPool(nn.Module):
    """KataGo's global pooling: the board's mean and max of every channel, mapped to a per-channel bias added at
    every cell, so a cell's features (and the policy read next to the head) can depend on the whole board."""
    def __init__(self, c):
        super().__init__()
        self.fc = nn.Linear(2 * c, c)

    def forward(self, z):
        return torch.relu(z + self.fc(torch.cat([z.mean((2, 3)), z.amax((2, 3))], 1))[:, :, None, None])


class AZNet(nn.Module):
    def __init__(self, c=48, blocks=6, gpool=False, own=False, fut=False):
        super().__init__()
        self.cfg = dict(c=c, blocks=blocks, gpool=gpool)
        if own:                                     # only then, so the nets without the head keep their old cfg
            self.cfg["own"] = True
        if fut:
            self.cfg["fut"] = True
        self.stem = nn.Sequential(nn.Conv2d(PLANES, c, 3, padding=1, padding_mode="circular", bias=False),
                                  nn.BatchNorm2d(c), nn.ReLU())
        layers = [Block(c) for _ in range(blocks)]
        if gpool:                                   # one in the middle of the trunk, one before the policy
            layers.insert(blocks // 2, GPool(c))
        self.body = nn.Sequential(*layers)
        self.pgp = GPool(c) if gpool else nn.Identity()
        self.pol = nn.Conv2d(c, 1, 1)
        self.val = nn.Sequential(nn.Linear(3 * c, 64), nn.ReLU(), nn.Linear(64, 1))
        self.own = nn.Conv2d(c, 3, 1) if own else None
        self.fut = nn.Conv2d(c, len(FUT), 1) if fut else None

    def forward(self, x, with_own=False, with_fut=False):
        n = x.shape[-1]
        z = self.body(self.stem(x))
        pm = self.pol(self.pgp(z)).flatten(1)
        logits = pm[:, move_cells(n)]
        centre = z[:, :, n // 2, n // 2]
        h = torch.cat([z.mean((2, 3)), z.amax((2, 3)), centre], 1)
        v = torch.sigmoid(self.val(h)).squeeze(1)
        return (logits, v) + ((self.own(z),) if with_own else ()) + ((self.fut(z),) if with_fut else ())


class GBlock(nn.Module):
    """A residual block with group norm (statistics per sample, not per batch: the same weights serve every scale)."""
    def __init__(self, c, dil=1):
        super().__init__()
        self.a = nn.Conv2d(c, c, 3, padding=dil, dilation=dil, padding_mode="circular", bias=False)
        self.na = nn.GroupNorm(8, c)
        self.b = nn.Conv2d(c, c, 3, padding=dil, dilation=dil, padding_mode="circular", bias=False)
        self.nb = nn.GroupNorm(8, c)

    def forward(self, x):
        return torch.relu(x + self.nb(self.b(torch.relu(self.na(self.a(x))))))


class Heads(nn.Module):
    """The policy / value / ownership heads of AZNet, on full-resolution features z."""
    def __init__(self, c, own, fut=False):
        super().__init__()
        self.pol = nn.Conv2d(c, 1, 1)
        self.val = nn.Sequential(nn.Linear(3 * c, 64), nn.ReLU(), nn.Linear(64, 1))
        self.own = nn.Conv2d(c, 3, 1) if own else None
        self.fut = nn.Conv2d(c, len(FUT), 1) if fut else None

    def forward(self, z, with_own, with_fut=False):
        n = z.shape[-1]
        logits = self.pol(z).flatten(1)[:, move_cells(n)]
        h = torch.cat([z.mean((2, 3)), z.amax((2, 3)), z[:, :, n // 2, n // 2]], 1)
        v = torch.sigmoid(self.val(h)).squeeze(1)
        return (logits, v) + ((self.own(z),) if with_own else ()) + ((self.fut(z),) if with_fut else ())


class MSNet(nn.Module):
    """Whole board at full resolution: a pyramid with SHARED weights. At every scale the same blocks (depth of them)
    refine the features on the way down; the board is halved (2x2 mean and max, mixed by a shared 1x1 conv) until it
    is 1x1; on the way up each scale's features are upsampled, merged with that scale's own (shared 1x1 conv) and
    refined by the same up blocks. Every output cell depends on the exact layout of the whole board, and a bigger
    board only adds levels: the weights do not depend on the size (32 -> 5 halvings, 128 -> 7)."""
    def __init__(self, c=32, depth=1, own=False, fut=False, arch="ms"):
        super().__init__()
        self.cfg = dict(arch="ms", c=c, depth=depth)
        if own:
            self.cfg["own"] = True
        if fut:
            self.cfg["fut"] = True
        self.stem = nn.Sequential(nn.Conv2d(PLANES, c, 3, padding=1, padding_mode="circular", bias=False),
                                  nn.GroupNorm(8, c), nn.ReLU())
        self.down = nn.Sequential(*[GBlock(c) for _ in range(depth)])
        self.pool = nn.Conv2d(2 * c, c, 1)
        self.merge = nn.Conv2d(2 * c, c, 1)
        self.up = nn.Sequential(*[GBlock(c) for _ in range(depth)])
        self.heads = Heads(c, own, fut)
        self.own, self.fut = self.heads.own, self.heads.fut

    def forward(self, x, with_own=False, with_fut=False):
        z = self.down(self.stem(x)); skips = []
        while z.shape[-1] > 1:
            skips.append(z)
            z = torch.relu(self.pool(torch.cat([nn.functional.avg_pool2d(z, 2), nn.functional.max_pool2d(z, 2)], 1)))
            z = self.down(z)
        for s in reversed(skips):
            z = nn.functional.interpolate(z, size=s.shape[-2:], mode="nearest")
            z = self.up(torch.relu(self.merge(torch.cat([z, s], 1))))
        return self.heads(z, with_own, with_fut)


class DilNet(nn.Module):
    """A residual trunk whose blocks look further each time (dilations 1, 2, 4, 8, 16, then back down): the view
    covers a 32x32 board from every cell, but the reach is fixed by the dilations (it does not grow with the board)."""
    DILS = (1, 2, 4, 8, 16, 8, 4, 2)

    def __init__(self, c=32, own=False, fut=False, arch="dil"):
        super().__init__()
        self.cfg = dict(arch="dil", c=c)
        if own:
            self.cfg["own"] = True
        if fut:
            self.cfg["fut"] = True
        self.stem = nn.Sequential(nn.Conv2d(PLANES, c, 3, padding=1, padding_mode="circular", bias=False),
                                  nn.GroupNorm(8, c), nn.ReLU())
        self.body = nn.Sequential(*[GBlock(c, d) for d in self.DILS])
        self.heads = Heads(c, own, fut)
        self.own, self.fut = self.heads.own, self.heads.fut

    def forward(self, x, with_own=False, with_fut=False):
        return self.heads(self.body(self.stem(x)), with_own, with_fut)


def make_net(cfg):
    """Any of the nets from its cfg (a saved net's d["cfg"])."""
    cfg = dict(cfg); arch = cfg.pop("arch", "res")
    return {"res": AZNet, "ms": MSNet, "dil": DilNet}[arch](**cfg)
