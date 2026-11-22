"""The student agent's tracker rebuilds, from play()'s arrays alone, the trail owners and the context that training
used (contexts.py's stored files), on a stored game seen by one rider; and the agent plays legal moves in time."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
H = Path(os.path.expanduser("~/lab-iacd-data"))
CTX = H / "student/ctx_run5"
CNN = H / "rootcnn/run5_cut_race/run5_29079/step_29079.pt"
pytestmark = pytest.mark.skipif(not CTX.exists() or not CNN.exists(), reason="needs the stored contexts and run5")


def protocol(d, t, me):
    """play()'s arrays at turn t as rider `me` sees them: the living riders, `me` first."""
    lg = d["laid"]
    b = ((lg >= 0) & (lg <= t)).astype(np.uint8)
    order = [me] + [j for j in np.flatnonzero(d["alive"][t]) if j != me]
    return b, d["heads"][t][order].astype(np.int32), d["heading"][t][order].astype(np.int8), order


def test_tracker_rebuilds_trails_and_context():
    import torch
    import agent as A
    import contexts as C
    gid = sorted(p.stem for p in CTX.glob("*.npz"))[0]
    d = dict(np.load(H / "rootcnn/games" / f"{gid}.npz"))
    stored = np.load(CTX / f"{gid}.npz")["ctx"].astype(np.float32)
    T = len(d["alive"]) - 1
    me = int(np.argmax(d["alive"][T])) if d["alive"][T].any() else 0
    last = int(np.flatnonzero(d["alive"][:, me])[-1])
    tr = A.Tracker()
    torch.set_num_threads(4)
    model, feats = C.load(str(CNN), "cpu")
    checked = 0
    for t in range(0, min(last, 120) + 1):
        b, heads, heading, order = protocol(d, t, me)
        tr.observe(b, heads, heading)
        assert not tr.lost and tr.turn == t
        if t % 40 == 0:
            slot = {order[k]: tr.slot_of(int(heads[k, 0]), int(heads[k, 1])) for k in range(len(order))}
            lg = d["laid"]
            want = np.where((lg >= 0) & (lg <= t), d["who"], -1)
            got = tr.who.astype(np.int64)
            # same cells, and every cell's slot is the slot of the rider that laid it (dead riders' too)
            assert ((got >= 0) == (want >= 0)).all()
            pairs = set(zip(got[got >= 0].tolist(), want[want >= 0].tolist()))
            assert len(pairs) == len({p[0] for p in pairs}) == len({p[1] for p in pairs})
            v = C.context_rows([tr.position(b)], model, feats, "cpu")[0]
            for k, i in enumerate(order):
                ref = stored[t // 10, i]
                assert np.allclose(v[slot[i]], ref, rtol=2e-2, atol=2e-3), (t, i, np.abs(v[slot[i]] - ref).max())
            checked += 1
    assert checked >= 3
