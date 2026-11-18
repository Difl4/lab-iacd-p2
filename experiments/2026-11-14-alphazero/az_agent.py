"""The pilot's net + search as a play(board, position, opponent_heads) for tron.evaluate (the gate). Settings from
the environment at import: AZ_NET (weights), AZ_SIMS (simulations per move, default 64). No noise, most visited
move. A rider already sealed fills with our filler."""
import os

import numpy as np
import torch

import game as G
import selfplay as S
from tron.encoding import from_protocol, move_name
from tron.optimized.fill import nb_fill_move

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
S.HALF = DEV.type == "cuda" and torch.cuda.get_device_capability()[0] >= 7
NET = S.load_net(os.environ["AZ_NET"], DEV)
SIMS = int(os.environ.get("AZ_SIMS", "64"))


def play(board, position, opponent_heads):
    b, heads, heading, alive = from_protocol(board, position, opponent_heads)
    R = len(alive)
    st = dict(board=b.copy(), heads=heads.copy(), heading=heading.copy(), alive=alive.copy(),
              death=np.full(R, -1, np.int32), sealed=np.zeros(R, np.bool_), fixed=np.full(R, -1, np.int32), turn=0)
    G.seal(st["board"], st["heads"], st["heading"], st["alive"], st["sealed"], st["fixed"], 0, False)
    if st["sealed"][0]:
        return move_name(int(nb_fill_move(b.copy(), heads, heading, 0)))
    root = S.Node(st)
    for _ in range(SIMS + 1):
        path, leaf = S.descend(root)
        if not leaf.terminal:
            S.evaluate(NET, [leaf], DEV)
        S.backup(path, leaf.V)
    n = root.N[0] * root.legal[0]
    m = int(np.argmax(n)) if n.sum() > 0 else (int(np.argmax(root.legal[0])) if root.legal[0].any() else 0)
    return move_name(m)
