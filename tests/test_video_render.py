"""experiments/2026-12-06-video/render.py: a clip's spans become FPS frames a second, first and last turn included,
and the seeds' clip centres on the opening turn where the twenty seeds disagree most (not a later one)."""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _render():
    spec = importlib.util.spec_from_file_location("render", ROOT / "experiments/2026-12-06-video/render.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_a_span_is_fps_frames_a_second_ends_included():
    R = _render()
    ts = list(R.Clip("x", [(10, 40, 2), (40, 40, 1)]).turns())
    assert len(ts) == 3 * R.FPS and ts[0] == 10 and ts[2 * R.FPS - 1] == 40 and set(ts[2 * R.FPS:]) == {40}
    assert ts == sorted(ts)


def test_the_seeds_clip_sits_on_the_widest_opening_disagreement():
    R = _render()
    T = 600
    each = np.full((T, 20, 3), 1 / 3, np.float32)
    each[250, 0] = [1, 0, 0]                              # the widest in the opening
    each[500, 0] = [1, 0, 0]
    each[500, 1] = [0, 1, 0]                              # wider, but after the opening
    each[100, 0] = [0.6, 0.2, 0.2]
    nums = dict(turn=np.arange(T), each=each)
    seeds = [c for c in R.clips(nums, T - 1) if c.panel == "seeds"][0]
    assert {a for a, b, s in seeds.spans} | {b for a, b, s in seeds.spans} >= {230, 258}
