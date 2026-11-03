"""Readable per-game implementations: the reference for `tron.optimized`, and the play-time fallback.

Every function here has a Numba twin in `tron.optimized` with the same name prefixed by `nb_`, the same
arguments and the same result; `tests/test_twins.py` holds them to it. Write a new feature here first,
prove it, then port it.
"""
