"""Every open-game decision (alive, >= 2 free moves, not yet alone in its region) of every rider in the staff's
transcripts, with features.move_features for its three moves.   python decisions.py TRANSCRIPTS.zip OUT.npz"""
import re
import sys
import zipfile

import numpy as np

from data.import_games import parse_transcript
from tron.optimized.fill import nb_isolated
from tron.optimized.rules import nb_step

from features import F, move_features


def main(zpath, out):
    z = zipfile.ZipFile(zpath)
    X, legal, move, prevs, team, game, turnv = [], [], [], [], [], [], []
    for name in sorted(x for x in z.namelist() if re.match(r"\d{4}-\d\d-\d\d/\d+\.txt$", x)):
        g = parse_transcript(z.read(name).decode())
        T, n = g["teams"], g["size"]
        k = len(T)
        mv = g["moves"].astype(np.int32)
        board = np.zeros((n, n), np.uint8)
        heads = g["starts"][:, :2].astype(np.int32).copy()
        heading = g["starts"][:, 2].astype(np.int32).copy()
        board[heads[:, 0], heads[:, 1]] = 1
        alive = np.ones(k, np.bool_)
        death = np.full(k, -1, np.int32)
        prev = np.zeros(k, np.int32)
        last_side = np.zeros(k, np.int32)
        run = np.zeros(k, np.int32)
        sealed = np.zeros(k, np.bool_)
        mark = np.zeros((n, n), np.int32)
        qr, qc = np.zeros(256, np.int32), np.zeros(256, np.int32)
        stamp = 0
        feats = np.zeros((3, F))
        for t in range(len(mv)):
            if alive.sum() <= 1:
                break
            for i in np.flatnonzero(alive):
                if not sealed[i] and nb_isolated(board, heads, alive, i):
                    sealed[i] = True
                if sealed[i]:
                    continue
                cnt, stamp = move_features(board, heads, heading, alive, i, prev[i], mark, stamp, qr, qc, feats,
                                           last_side[i], run[i])
                if cnt < 2:
                    continue
                X.append(feats.copy())
                legal.append(feats[:, 5] > 0)
                move.append(mv[t, i])
                prevs.append(prev[i])
                team.append(T[i])
                game.append(name[:-4])
                turnv.append(t)
            prev = (mv[t] != 0).astype(np.int32)
            last_side = np.where(mv[t] != 0, mv[t], last_side).astype(np.int32)
            run = np.where(mv[t] == 0, run + 1, 0).astype(np.int32)
            nb_step(board, heads, heading, alive, death, t, mv[t])
        print(name, len(X), flush=True)
    np.savez_compressed(out, X=np.array(X, np.float32), legal=np.array(legal), move=np.array(move, np.int8),
                        prev=np.array(prevs, np.int8), team=np.array(team), game=np.array(game),
                        turn=np.array(turnv, np.int32))


if __name__ == "__main__":
    main(*sys.argv[1:3])
