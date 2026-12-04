"""Team-clone rows (team_data.py, 1 Dec, Tiago: stand-ins for the tournament teams as networks that play the move
directly, no search; from head A's builder). TEAM env: one team; every turn of the whole game (sealed or not) where its
rider has >= 2 legal moves, the move it made (fatal ones included: crashing is part of a team's strength); no MLP input.
Head A's original description, for the parts kept:
Head A's rows (1 Dec, Tiago: a whole-board CNN prior; head A = the top teams' moves, as a correction on the MLP).
For one staff game (staff_rootcnn format: heads, heading, alive per turn; laid = the turn each cell was taken, who =
the rider that took it), every turn t where a rider of TEAMS (cnn2/top_teams.json, frozen before training) is alive,
not yet sealed off (nb_isolated), has >= 2 legal moves and survives its move: the move it made (0 straight, 1 left,
2 right), the legal mask, and the deployed MLP's play-time input for that rider (fovea_root.inputs over nb_net_input,
as teach_rows.py builds it), so the training can add its correction to the MLP's own logits.
usage: heada_data.py OUT_DIR GAME_ID [GAME_ID ...]   (one OUT_DIR/<game>.npz each; teams from TEAMS_JSON)"""
import json, os, sys
import numpy as np

S = os.path.expanduser(os.environ.get("STAFF_DIR", "~/lab-iacd-data/staff_rootcnn"))
DR, DC = (-1, 0, 1, 0), (0, 1, 0, -1)
TEAMS = {os.environ["TEAM"]}
META = json.load(open(f"{S}/meta.json"))


def board_at(laid, t):
    """The board before move t: every cell taken at turn <= t (the starts are turn 0)."""
    return ((laid >= 0) & (laid <= t)).astype(np.uint8)


def rows(gid):
    d = np.load(f"{S}/{gid}.npz"); m = META[gid]
    H, D, A, laid = d["heads"].astype(np.int32), d["heading"].astype(np.int32), d["alive"], d["laid"]
    n = laid.shape[0]
    mine = [i for i, t in enumerate(m["seats"]) if t in TEAMS]
    out = dict(t=[], rider=[], move=[], legal=[])
    sealed = set()
    for t in range(H.shape[0] - 1):
        live = [i for i in mine if A[t, i] and i not in sealed]
        if not live:
            continue
        b = board_at(laid, t)
        h, hg, a = H[t], D[t], A[t].copy()
        for i in live:
            legal = np.array([not b[(h[i, 0] + DR[(hg[i] + s) % 4]) % n, (h[i, 1] + DC[(hg[i] + s) % 4]) % n]
                              for s in (0, -1, 1)])
            if legal.sum() < 2:
                continue
            turn = (int(D[t + 1, i]) - int(hg[i])) % 4
            move = {0: 0, 3: 1, 1: 2}.get(turn)
            if move is None:
                continue                                    # a reversal: the crash turn of a dead rider, no move to read
            if not legal[move] and A[t + 1, i]:
                raise AssertionError(f"{gid} t {t} rider {i}: heading {hg[i]} -> {D[t + 1, i]} is not a legal move")
            out["t"].append(t); out["rider"].append(i); out["move"].append(move); out["legal"].append(legal)
    return {k: np.array(v) for k, v in out.items()}


if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    for gid in sys.argv[2:]:
        if os.path.exists(f"{out}/{gid}.npz"):
            continue
        r = rows(gid)
        np.savez_compressed(f"{out}/{gid}.npz.tmp.npz", **r, date=META[gid]["date"])
        os.replace(f"{out}/{gid}.npz.tmp.npz", f"{out}/{gid}.npz")
        print(gid, META[gid]["date"], len(r["t"]), "rows", flush=True)
