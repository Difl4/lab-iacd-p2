"""The learned root-prior strength's features and gate, shared by k_fit.py (training) and agent.play_learned (play):
k = K_MAX * sigmoid(w . features), a continuous k per move (21 Nov, Tiago)."""
import numpy as np

K_MAX = 2.0
NAMES = ("bias", "turn/500", "alive/16", "H(mlp)", "H(net1)", "max mlp", "|mlp-net1|", "log2(iters/4800)")


def features(turn, alive, p_net, p_mlp, iters):
    """(n, len(NAMES)) from arrays over positions: the game turn, riders alive, net1's and the MLP's root priors
    (n, 3), and the search's iterations per tree."""
    def ent(p):
        q = np.clip(p, 1e-9, 1)
        return -(q * np.log(q)).sum(-1) / np.log(3)
    turn, alive, iters = (np.asarray(v, float) for v in (turn, alive, iters))
    return np.stack([np.ones(len(turn)), turn / 500, alive / 16, ent(p_mlp), ent(p_net), p_mlp.max(-1),
                     0.5 * np.abs(p_mlp - p_net).sum(-1), np.log2(iters / 4800)], 1)


def k_of(w, x):
    return K_MAX / (1 + np.exp(-x @ w))
