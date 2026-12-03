"""A clone seat (field_seats.Clone) builds, from what play() is given each turn (board, its head and heading, the others'
heads and headings) and its own recorded path, EXACTLY the input the training built for that rider from the game's
arrays (heada_feats.py: trail_cnn.inputs over nb_voronoi_owner and the game's `who`), on every turn of a staff game."""
import json, os
import numpy as np


def test_clone_inputs_match_training():
    os.environ.setdefault("FIELD_TMP", "/tmp")
    import field_seats as S
    from agents.mcts import trail_cnn as C
    from tron.optimized.features import nb_voronoi_owner
    S_DIR = os.path.expanduser("~/lab-iacd-data/staff_rootcnn")
    meta = json.load(open(f"{S_DIR}/meta.json"))
    gid = next(g for g, m in meta.items() if "aarv_the_legacy" in m["seats"] and m["date"] == "2026-11-30")
    i = meta[gid]["seats"].index("aarv_the_legacy")
    d = np.load(f"{S_DIR}/{gid}.npz"); H, D, A, laid, who = d["heads"], d["heading"], d["alive"], d["laid"], d["who"]
    seat = S.Clone("aarv_the_legacy"); checked = 0
    for t in range(H.shape[0] - 1):
        if not A[t, i]:
            break
        occ = (laid >= 0) & (laid <= t); b = occ.astype(np.uint8)
        pos = (int(H[t, i, 0]), int(H[t, i, 1]), S._DIRS[D[t, i]])
        opp = [(int(H[t, j, 0]), int(H[t, j, 1]), S._DIRS[D[t, j]]) for j in range(A.shape[1]) if A[t, j] and j != i]
        x, _, _ = seat.inputs(b, pos, opp)
        owner = np.asarray(nb_voronoi_owner(b, H[t].astype(np.int32), A[t].copy()))
        want = C.inputs(owner, np.where(occ, who, -1), occ, H[t].astype(np.int32), D[t].astype(np.int32), A[t].copy())[i]
        assert np.array_equal(x, want), (t, [k for k in range(11) if not np.array_equal(x[k], want[k])])
        checked += 1
    assert checked >= 100


def _replay_agreement(team, seat):
    import field_seats as S
    S_DIR = os.path.expanduser("~/lab-iacd-data/staff_rootcnn"); meta = json.load(open(f"{S_DIR}/meta.json"))
    gid = next(g for g, m in sorted(meta.items()) if team in m["seats"] and m["date"] == "2026-11-30")
    i = meta[gid]["seats"].index(team)
    d = np.load(f"{S_DIR}/{gid}.npz"); H, D, A, laid = d["heads"], d["heading"], d["alive"], d["laid"]
    same, n = 0, 0
    for t in range(H.shape[0] - 1):
        if not (A[t, i] and A[t + 1, i]):
            break
        b = ((laid >= 0) & (laid <= t)).astype(np.uint8)
        pos = (int(H[t, i, 0]), int(H[t, i, 1]), S._DIRS[D[t, i]])
        opp = [(int(H[t, j, 0]), int(H[t, j, 1]), S._DIRS[D[t, j]]) for j in range(A.shape[1]) if A[t, j] and j != i]
        mv = seat(b.tolist(), pos, opp)
        real = {0: "forward", 3: "left", 1: "right"}.get((int(D[t + 1, i]) - int(D[t, i])) % 4)
        same += mv == real; n += 1
    return same / n, n


def test_hybrids_replay_their_team():
    """End to end, every turn of a test-day game as play() would be called: the Tronyaty hybrid (voronoi_greedy, which
    matched Tronyaty's moves 99-100% in phase_agree) reproduces Tronyaty's real moves; the aarv hybrid (its clone)
    agrees with aarv about as often as measured offline (~.85)."""
    import field_seats as S
    r, n = _replay_agreement("Tronyaty", S.Hybrid("Tronyaty"))
    assert n >= 100 and r >= 0.98, (r, n)
    r, n = _replay_agreement("aarv_the_legacy", S.Hybrid("aarv_the_legacy"))
    assert n >= 100 and r >= 0.80, (r, n)
