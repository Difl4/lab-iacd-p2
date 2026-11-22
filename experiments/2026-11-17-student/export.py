"""The u4 student's weights for the search (agents/mcts/student.py): the layers transposed so one input is one row,
the value head's final-place output, the context's standardisation and the u4 coarse layout (fovea's band index).

    python export.py MODEL.pt OUT.npz
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

os.environ["FOVEA_LAYOUT"] = "u4"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "2026-11-13-foveated-mlp" / "fovea"))
import fovea as FV  # noqa: E402

FINAL = 2       # student.OUTPUTS: place_at_100, place_at_300, final_place


def export(model_path, out):
    s = torch.load(model_path, map_location="cpu")
    assert FV.COARSE == len(FV.BAND_COUNT)
    w1 = s["u4.0.weight"].numpy()
    nf = len(s["facts_mean"]) if "facts_mean" in s else 0
    assert w1.shape[1] == 15 * 15 * 3 + 1 + FV.COARSE + FV.HEADS + nf + len(s["ctx_mean"]), w1.shape
    np.savez(out, w1t=np.ascontiguousarray(w1.T), b1=s["u4.0.bias"].numpy(),
             w2t=np.ascontiguousarray(s["u4.2.weight"].numpy().T), b2=s["u4.2.bias"].numpy(),
             wv=s["value.weight"].numpy()[FINAL], bv=s["value.bias"].numpy()[FINAL:FINAL + 1],
             band_idx=FV.BAND_IDX.astype(np.int64), band_count=FV.BAND_COUNT.astype(np.float32),
             mu=s["ctx_mean"].numpy(), sd=s["ctx_std"].numpy(),
             fmu=s["facts_mean"].numpy() if nf else np.zeros(0, np.float32),
             fsd=s["facts_std"].numpy() if nf else np.ones(0, np.float32))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("out")
    a = ap.parse_args()
    export(a.model, a.out)
