"""agent.py's choice of where the root CNN runs: a GPU only when it gives the CPU's numbers faster; otherwise a core
kept for the CNN; any GPU failure falls back to the CPU."""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEPS = Path(os.environ.get("MCTS_STUDENT_DEPS", HERE.parent))
sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(DEPS / "2026-11-10-root-cnn")]

import agent as A  # noqa: E402


def test_a_working_faster_gpu_keeps_every_core_for_trees():
    assert A.choose(8, False, (1e-5, 0.07, 1.5)) == {"device": "cuda", "threads": None, "charge": False}


def test_without_a_usable_gpu_one_core_is_kept_for_the_cnn():
    for gpu in (None, (0.2, 0.07, 1.5), (1e-5, 2.0, 1.5)):       # none, wrong numbers, slower than the CPU
        assert A.choose(8, False, gpu) == {"device": "cpu", "threads": 7, "charge": False}
    assert A.choose(1, False, None)["threads"] == 1


def test_threads_set_from_outside_are_kept_and_the_thread_charged():
    assert A.choose(20, True, None) == {"device": "cpu", "threads": None, "charge": True}


def test_a_failing_gpu_means_the_cpu(monkeypatch):
    import torch
    import contexts as C
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    real = C.load

    def load(path, dev):
        if dev == "cuda":
            raise RuntimeError("hipErrorLaunchFailure")
        return real(path, dev)
    monkeypatch.setattr(C, "load", load)
    b = np.zeros((A.S.N, A.S.N), np.uint8)
    tr = A.Tracker()
    h0 = np.array([[10, 10], [60, 60]], np.int32)
    b[h0[:, 0], h0[:, 1]] = 1
    tr.observe(b, h0, np.zeros(2, np.int8))
    cnn = os.path.expanduser("~/lab-iacd-data/rootcnn/run5_cut_race/run5_29079/step_29079.pt")
    assert A.probe_gpu(cnn, tr.snapshot(b)) is None


def test_on_a_gpu_the_context_is_this_turns(monkeypatch):
    st = A.Student.__new__(A.Student)
    st.contextless, st.pending, st.ctx, st.device = False, None, None, "cuda"
    st.tracker, st.lock = A.Tracker(), __import__("threading").Lock()
    done = []
    monkeypatch.setattr(st, "_compute", lambda game, turn, snap: done.append(turn), raising=False)
    b = np.zeros((A.S.N, A.S.N), np.uint8)
    h0 = np.array([[10, 10], [60, 60]], np.int32)
    b[h0[:, 0], h0[:, 1]] = 1
    st.observe(b, h0, np.zeros(2, np.int8))
    assert done == [st.tracker.turn] and st.pending is None           # computed in the call, not left to a thread
